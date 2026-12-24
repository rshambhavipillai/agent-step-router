"""Trajectory replay: feed original conversations to real models, record tokens.

The replay uses the original question-bank messages at every step (not the
model's output) so all policies see the same context, making costs directly
comparable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.eval.data import TIER_ID_TO_NAME
from src.router.cost import TIER_CACHE_READ_USD_PER_1M, TIER_OUTPUT_USD_PER_1M

if TYPE_CHECKING:
    import pandas as pd

    from src.live.model_pool import ModelPool


@dataclass
class StepResult:
    """Token counts and cost for one replayed step."""

    task_key: str
    step_index: int
    tier: str
    model_id: str
    prompt_tokens: int
    completion_tokens: int
    estimated_cost_usd: float


def estimated_cost(tier: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Estimated cost = prompt × cache_read_price + completion × output_price.

    Uses cache_read (not cache_write) because in a warm-cache scenario the
    prompt prefix is already cached. This gives the most favourable cost
    estimate for each tier, matching the "estimated cost" intent.
    """
    return (
        prompt_tokens * TIER_CACHE_READ_USD_PER_1M[tier]
        + completion_tokens * TIER_OUTPUT_USD_PER_1M[tier]
    ) / 1_000_000


def replay_trajectory(
    steps: list[dict],
    tier_sequence: list[str],
    model_pool: ModelPool,
    task_key: str,
) -> list[StepResult]:
    """Replay one trajectory, generating at each step with the policy's model.

    Parameters
    ----------
    steps : list[dict]
        Question-bank rows for one trajectory, sorted by step_index.
    tier_sequence : list[str]
        Tier name per step (from the policy).
    model_pool : ModelPool
        Handles model loading and generation.
    task_key : str
        Identifier for this trajectory (benchmark||instance_id).
    """
    if len(steps) != len(tier_sequence):
        raise ValueError(
            f"steps ({len(steps)}) and tier_sequence ({len(tier_sequence)}) "
            f"must have the same length"
        )

    results: list[StepResult] = []
    for step_row, tier in zip(steps, tier_sequence):
        model_pool.ensure_loaded(tier)
        model_id = model_pool.model_id_for_tier(tier)
        messages = step_row["messages"]
        functions = step_row.get("functions")
        if not isinstance(functions, list):
            functions = None

        gen = model_pool.generate(messages, functions)

        cost = estimated_cost(tier, gen.prompt_tokens, gen.completion_tokens)
        results.append(
            StepResult(
                task_key=task_key,
                step_index=step_row.get("step_index", 0),
                tier=tier,
                model_id=model_id,
                prompt_tokens=gen.prompt_tokens,
                completion_tokens=gen.completion_tokens,
                estimated_cost_usd=cost,
            )
        )

    return results


def select_tasks(
    df: pd.DataFrame,
    n: int = 30,
    seed: int = 42,
) -> list[str]:
    """Select *n* trajectory keys, stratified by workload.

    Prioritises multi-step trajectories. Returns a list of trajectory keys
    (benchmark||instance_id).

    Distribution: 10 swebench, 8 bfcl, 6 mtrag, 4 qmsum, 2 pinchbench.
    """
    import numpy as np

    rng = np.random.default_rng(seed)

    targets = {
        "swebench": 10,
        "bfcl": 8,
        "mtrag": 6,
        "qmsum": 4,
        "pinchbench": 2,
    }

    traj_steps: dict[str, dict] = {}
    for _, row in df.iterrows():
        key = f"{row['benchmark']}||{row['instance_id']}"
        if key not in traj_steps:
            traj_steps[key] = {
                "benchmark": row["benchmark"],
                "total_steps": row["total_steps"],
            }

    selected: list[str] = []
    for workload, count in targets.items():
        candidates = [
            k for k, v in traj_steps.items() if v["benchmark"] == workload
        ]
        multi = [k for k in candidates if traj_steps[k]["total_steps"] > 1]
        single = [k for k in candidates if traj_steps[k]["total_steps"] == 1]

        multi_sorted = sorted(multi)
        single_sorted = sorted(single)

        pool = multi_sorted + single_sorted

        pick_n = min(count, len(pool))
        if pick_n <= 0:
            continue
        idx = rng.choice(len(pool), size=pick_n, replace=False)
        idx = sorted(idx)
        selected.extend(pool[i] for i in idx)

    return selected


def build_tier_sequences(
    task_keys: list[str],
    df: pd.DataFrame,
    router_policy,
    switching_policy,
) -> dict[str, dict[str, list[str]]]:
    """Pre-compute tier sequences for every (task, policy) pair.

    Returns ``{task_key: {policy_name: [tier_name, ...]}}``.
    """
    from src.router.policies import shuffled_control

    result: dict[str, dict[str, list[str]]] = {}

    for task_key in task_keys:
        benchmark, instance_id = task_key.split("||", 1)
        traj = df[
            (df["benchmark"] == benchmark) & (df["instance_id"] == instance_id)
        ].sort_values("step_index")
        n_steps = len(traj)

        always_largest = ["high"] * n_steps

        router_preds = router_policy.predict(traj)
        router_tiers = [TIER_ID_TO_NAME[int(p)] for p in router_preds]

        sw_preds = switching_policy.apply(router_preds, traj)
        switching_tiers = [TIER_ID_TO_NAME[int(p)] for p in sw_preds]

        shuf_preds = shuffled_control(router_preds)
        shuffled_tiers = [TIER_ID_TO_NAME[int(p)] for p in shuf_preds]

        result[task_key] = {
            "always_largest": always_largest,
            "router": router_tiers,
            "switching_aware": switching_tiers,
            "shuffled": shuffled_tiers,
        }

    return result


def batch_steps_by_model(
    task_keys: list[str],
    tier_sequences: dict[str, dict[str, list[str]]],
    df: pd.DataFrame,
    tier_to_model: dict[str, str],
) -> dict[str, list[dict]]:
    """Group all (task, policy, step) entries by model_id for batched loading.

    Returns ``{model_id: [{"task_key", "policy", "step_index", "tier",
    "messages", "functions"}, ...]}``.
    """
    batches: dict[str, list[dict]] = {}

    for task_key in task_keys:
        benchmark, instance_id = task_key.split("||", 1)
        traj = df[
            (df["benchmark"] == benchmark) & (df["instance_id"] == instance_id)
        ].sort_values("step_index")
        rows = list(traj.to_dict("records"))

        for policy_name, tiers in tier_sequences[task_key].items():
            for step_row, tier in zip(rows, tiers):
                model_id = tier_to_model[tier]
                if model_id not in batches:
                    batches[model_id] = []
                functions = step_row.get("functions")
                if not isinstance(functions, list):
                    functions = None
                batches[model_id].append({
                    "task_key": task_key,
                    "policy": policy_name,
                    "step_index": step_row["step_index"],
                    "tier": tier,
                    "messages": step_row["messages"],
                    "functions": functions,
                })

    return batches
