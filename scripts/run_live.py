"""Replay trajectories through real (or mock) models, report estimated cost.

Usage:
    python scripts/run_live.py                # on Kaggle with GPU
    python scripts/run_live.py --dry-run      # locally, no GPU
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.eval.data import load_question_bank, trajectory_grouped_split
from src.live.checkpoint import Checkpoint
from src.live.model_pool import MockModelPool, ModelPool
from src.live.replay import (
    StepResult,
    batch_steps_by_model,
    build_tier_sequences,
    estimated_cost,
    select_tasks,
)
from src.router.models import LGBMRouter
from src.router.policies import RouterPolicy, SwitchingAwarePolicy

POLICIES = ["always_largest", "router", "switching_aware", "shuffled"]


def _run_batched(
    task_keys: list[str],
    tier_sequences: dict[str, dict[str, list[str]]],
    df: pd.DataFrame,
    model_pool: ModelPool,
    checkpoint: Checkpoint,
) -> None:
    """Run all steps batched by model, saving after each (task, policy)."""
    batches = batch_steps_by_model(task_keys, tier_sequences, df, model_pool._tier_to_model)

    step_results: dict[tuple[str, str], dict[int, StepResult]] = {}

    for model_id in sorted(batches):
        entries = batches[model_id]
        if not entries:
            continue

        tier_for_load = entries[0]["tier"]
        model_pool.ensure_loaded(tier_for_load)
        print(f"  Loaded {model_id} ({len(entries)} steps)")

        for entry in entries:
            tk = entry["task_key"]
            pol = entry["policy"]
            if checkpoint.is_done(tk, pol):
                continue

            gen = model_pool.generate(entry["messages"], entry["functions"])
            cost = estimated_cost(entry["tier"], gen.prompt_tokens, gen.completion_tokens)
            sr = StepResult(
                task_key=tk,
                step_index=entry["step_index"],
                tier=entry["tier"],
                model_id=model_id,
                prompt_tokens=gen.prompt_tokens,
                completion_tokens=gen.completion_tokens,
                estimated_cost_usd=cost,
            )

            key = (tk, pol)
            if key not in step_results:
                step_results[key] = {}
            step_results[key][entry["step_index"]] = sr

    for (tk, pol), steps_dict in step_results.items():
        if checkpoint.is_done(tk, pol):
            continue
        ordered = [steps_dict[si] for si in sorted(steps_dict)]
        checkpoint.save_result(tk, pol, ordered)
        print(f"    Saved {tk} / {pol} ({len(ordered)} steps)")


def _proof_of_concept(df: pd.DataFrame, model_pool: ModelPool) -> None:
    """Prove one multi-step BFCL tool-calling task works."""
    bfcl_multi = df[
        (df["benchmark"] == "bfcl") & (df["total_steps"] > 1)
    ]
    if bfcl_multi.empty:
        print("  No multi-step BFCL trajectories found, skipping proof of concept.")
        return

    first_instance = bfcl_multi["instance_id"].iloc[0]
    traj = bfcl_multi[bfcl_multi["instance_id"] == first_instance].sort_values("step_index")
    print(f"  Task: bfcl/{first_instance} ({len(traj)} steps)")

    model_pool.ensure_loaded("mid")
    step1 = traj.iloc[0]
    messages = step1["messages"]
    functions = step1.get("functions")
    if not isinstance(functions, list):
        functions = None

    result = model_pool.generate(messages, functions)
    print(f"  Model: {model_pool.loaded_model_id}")
    print(f"  Prompt tokens: {result.prompt_tokens}")
    print(f"  Completion tokens: {result.completion_tokens}")
    print(f"  Response preview: {result.text[:200]}")
    if result.tool_calls:
        print(f"  Tool calls: {result.tool_calls}")
    print("  Proof of concept PASSED")


def _build_results_table(checkpoint: Checkpoint) -> pd.DataFrame:
    """Aggregate checkpoint records into a summary table."""
    records = checkpoint.load_all()
    if not records:
        return pd.DataFrame()

    rows = []
    for rec in records:
        rows.append({
            "task_key": rec["task_key"],
            "policy": rec["policy"],
            "n_steps": len(rec["steps"]),
            "prompt_tokens": rec["total_prompt_tokens"],
            "completion_tokens": rec["total_completion_tokens"],
            "estimated_cost_usd": rec["estimated_cost_usd"],
        })

    detail = pd.DataFrame(rows)

    summary = detail.groupby("policy").agg(
        tasks=("task_key", "nunique"),
        total_steps=("n_steps", "sum"),
        prompt_tokens=("prompt_tokens", "sum"),
        completion_tokens=("completion_tokens", "sum"),
        estimated_cost_usd=("estimated_cost_usd", "sum"),
    ).reset_index()

    baseline_cost = summary.loc[
        summary["policy"] == "always_largest", "estimated_cost_usd"
    ]
    if not baseline_cost.empty:
        base = baseline_cost.values[0]
        summary["savings_vs_largest_%"] = (
            (base - summary["estimated_cost_usd"]) / base * 100
        )
    else:
        summary["savings_vs_largest_%"] = 0.0

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Use MockModelPool (no GPU needed)",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Path to checkpoint file (default depends on --dry-run)",
    )
    parser.add_argument(
        "--tasks",
        type=int,
        default=30,
        help="Number of trajectories to replay",
    )
    args = parser.parse_args()

    print("Loading question bank...")
    df = load_question_bank()
    print(f"  {len(df)} steps, {df.groupby(['benchmark', 'instance_id']).ngroups} trajectories")

    print("\nSelecting tasks...")
    task_keys = select_tasks(df, n=args.tasks, seed=42)
    print(f"  Selected {len(task_keys)} trajectories")
    for wl in ["swebench", "bfcl", "mtrag", "qmsum", "pinchbench"]:
        count = sum(1 for tk in task_keys if tk.startswith(wl + "||"))
        if count:
            print(f"    {wl}: {count}")

    print("\nTraining router...")
    train, _ = trajectory_grouped_split(df)
    router = RouterPolicy(LGBMRouter())
    router.fit(train)
    switching = SwitchingAwarePolicy(h=5)

    print("\nBuilding tier sequences for all policies...")
    tier_sequences = build_tier_sequences(task_keys, df, router, switching)

    if args.checkpoint is None:
        args.checkpoint = (
            "results/mock_live_checkpoint.jsonl" if args.dry_run
            else "results/live_checkpoint.jsonl"
        )

    if args.dry_run:
        pool: ModelPool = MockModelPool()
        print("\n[DRY RUN — using MockModelPool]")
    else:
        pool = ModelPool()

    print("\n--- Proof of concept ---")
    _proof_of_concept(df, pool)

    print("\n--- Running trajectory replay ---")
    ckpt = Checkpoint(args.checkpoint)
    _run_batched(task_keys, tier_sequences, df, pool, ckpt)

    print("\n--- Results ---")
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    summary = _build_results_table(ckpt)
    if summary.empty:
        print("  No results (all tasks may have been skipped).")
        return

    prefix = "mock_" if args.dry_run else ""
    csv_path = results_dir / f"{prefix}live_results.csv"
    json_path = results_dir / f"{prefix}live_results.json"
    summary.to_csv(csv_path, index=False)
    summary.to_json(json_path, orient="records", indent=2)
    if args.dry_run:
        print("[MOCK — results from MockModelPool, not real inference]")
    print(summary.to_string(index=False))
    print(f"\nResults saved to {csv_path}")


if __name__ == "__main__":
    main()
