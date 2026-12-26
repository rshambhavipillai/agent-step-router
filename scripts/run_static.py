"""Run baselines and routers on the static question bank, save results.

Usage: python scripts/run_static.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.analyze_live import readme_section
from scripts.analyze_race import readme_section as race_section
from scripts.run_confidence import readme_section as confidence_section
from src.eval.baselines import BASELINES
from src.eval.data import (
    TIER_ID_TO_NAME,
    load_question_bank,
    trajectory_grouped_kfold,
    trajectory_key,
)
from src.eval.metrics import (
    exact_match_rate,
    step_pass_rate,
    trajectory_pass_rate,
    under_provision_rate,
)
from src.router.cost import (
    FALLBACK_OUTPUT_TOKENS,
    step_cost_cache_aware,
    step_cost_cache_ignored,
)
from src.router.models import LGBMRouter, LogisticRouter
from src.router.policies import RouterPolicy, SwitchingAwarePolicy, shuffled_control

# ---------------------------------------------------------------------------
# Cost helpers
# ---------------------------------------------------------------------------

def _total_cost_cache_ignored(df: pd.DataFrame, pred_tier_ids: np.ndarray) -> float:
    total = 0.0
    for i, tier_id in enumerate(pred_tier_ids):
        tier = TIER_ID_TO_NAME[int(tier_id)]
        msgs = df.iloc[i]["messages"]
        prompt_tokens = len(str(msgs)) // 4
        total += step_cost_cache_ignored(tier, prompt_tokens, FALLBACK_OUTPUT_TOKENS)
    return total


def _total_cost_cache_aware(df: pd.DataFrame, pred_tier_ids: np.ndarray) -> float:
    total = 0.0
    prev_tier: str | None = None
    prev_prompt_tokens = 0
    traj_keys = trajectory_key(df).values

    for i, tier_id in enumerate(pred_tier_ids):
        tier = TIER_ID_TO_NAME[int(tier_id)]
        msgs = df.iloc[i]["messages"]
        prompt_tokens = len(str(msgs)) // 4

        at_boundary = i == 0 or traj_keys[i] != traj_keys[i - 1]
        if at_boundary:
            prev_tier = None
            prev_prompt_tokens = 0

        if prev_tier is None or tier != prev_tier:
            total += step_cost_cache_aware(
                tier, FALLBACK_OUTPUT_TOKENS, cache_write_tokens=prompt_tokens
            )
        else:
            cache_read = min(prev_prompt_tokens, prompt_tokens)
            cache_write = max(prompt_tokens - prev_prompt_tokens, 0)
            total += step_cost_cache_aware(
                tier,
                FALLBACK_OUTPUT_TOKENS,
                cache_read_tokens=cache_read,
                cache_write_tokens=cache_write,
            )

        prev_tier = tier
        prev_prompt_tokens = prompt_tokens

    return total


# ---------------------------------------------------------------------------
# Evaluate a single policy on one fold
# ---------------------------------------------------------------------------

def _evaluate_policy(
    name: str,
    df: pd.DataFrame,
    preds: np.ndarray,
    high_cost_ignored: float,
    high_cost_aware: float,
) -> dict:
    gold = df["target_tier_id"].values
    df_eval = df.copy()
    df_eval["pred_tier_id"] = preds

    cost_ig = _total_cost_cache_ignored(df, preds)
    cost_aw = _total_cost_cache_aware(df, preds)

    if high_cost_ignored > 0:
        sav_ig = 100.0 * (high_cost_ignored - cost_ig) / high_cost_ignored
    else:
        sav_ig = 0.0
    if high_cost_aware > 0:
        sav_aw = 100.0 * (high_cost_aware - cost_aw) / high_cost_aware
    else:
        sav_aw = 0.0

    return {
        "policy": name,
        "step_pass_rate": step_pass_rate(preds, gold),
        "traj_pass_rate": trajectory_pass_rate(df_eval),
        "exact_match": exact_match_rate(preds, gold),
        "under_provision": under_provision_rate(preds, gold),
        "cost_ignored_usd": cost_ig,
        "cost_aware_usd": cost_aw,
        "savings_ignored_%": sav_ig,
        "savings_aware_%": sav_aw,
    }


# ---------------------------------------------------------------------------
# Single fold evaluation
# ---------------------------------------------------------------------------

def _run_one_fold(
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> pd.DataFrame:
    """Evaluate all baselines + routers on one (train, test) fold."""
    high_preds = np.full(len(test), 3, dtype=int)
    high_cost_ignored = _total_cost_cache_ignored(test, high_preds)
    high_cost_aware = _total_cost_cache_aware(test, high_preds)

    results = []

    for name, fn in BASELINES.items():
        if name in ("best_single_tier", "workload_only"):
            preds = fn(test, train_df=train)
        else:
            preds = fn(test)
        row = _evaluate_policy(name, test, preds, high_cost_ignored, high_cost_aware)
        results.append(row)

    for model_name, model_cls in [("logistic", LogisticRouter), ("lgbm", LGBMRouter)]:
        policy = RouterPolicy(model_cls())
        policy.fit(train)
        preds = policy.predict(test)

        row = _evaluate_policy(model_name, test, preds, high_cost_ignored, high_cost_aware)
        results.append(row)

        shuf_preds = shuffled_control(preds)
        shuf_row = _evaluate_policy(
            f"{model_name}_shuffled", test, shuf_preds, high_cost_ignored, high_cost_aware
        )
        results.append(shuf_row)

        for h in (3, 5):
            sw_policy = SwitchingAwarePolicy(h=h)
            sw_preds = sw_policy.apply(preds, test)
            sw_name = f"{model_name}_switch_h{h}"
            sw_row = _evaluate_policy(
                sw_name, test, sw_preds, high_cost_ignored, high_cost_aware
            )
            results.append(sw_row)

    return pd.DataFrame(results)


# ---------------------------------------------------------------------------
# K-fold aggregation
# ---------------------------------------------------------------------------

METRIC_COLS = [
    "step_pass_rate", "traj_pass_rate", "exact_match", "under_provision",
    "cost_ignored_usd", "cost_aware_usd", "savings_ignored_%", "savings_aware_%",
]


def run(
    subset: pd.DataFrame | None = None,
    label: str = "all",
    n_splits: int = 5,
) -> pd.DataFrame:
    """Evaluate with trajectory-grouped k-fold CV, return mean ± std."""
    df = subset if subset is not None else load_question_bank()

    fold_tables = []
    for fold_i, (train, test) in enumerate(trajectory_grouped_kfold(df, n_splits=n_splits)):
        print(f"  Fold {fold_i + 1}/{n_splits}: train={len(train)}, test={len(test)}")
        fold_tables.append(_run_one_fold(train, test))

    all_folds = pd.concat(fold_tables, ignore_index=True)
    grouped = all_folds.groupby("policy")

    rows = []
    for policy_name in fold_tables[0]["policy"]:
        g = grouped.get_group(policy_name)
        row: dict = {"policy": policy_name}
        for col in METRIC_COLS:
            row[col] = g[col].mean()
            row[f"{col}_std"] = g[col].std()
        rows.append(row)

    return pd.DataFrame(rows)


def main() -> None:
    print("Loading question bank...")
    df = load_question_bank()
    print(
        f"  {len(df)} steps, {df['benchmark'].nunique()} workloads, "
        f"{df.groupby(['benchmark', 'instance_id']).ngroups} trajectories\n"
    )

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    print("=" * 80)
    print("ALL WORKLOADS (5-fold CV)")
    print("=" * 80)
    table_all = run(df, "all")
    _print_table(table_all)

    print("\n" + "=" * 80)
    print("SWEBENCH ONLY (5-fold CV)")
    print("=" * 80)
    swe = df[df["benchmark"] == "swebench"].copy()
    table_swe = run(swe, "swebench")
    _print_table(table_swe)

    print("\n" + "=" * 80)
    print("NON-SWEBENCH (5-fold CV)")
    print("=" * 80)
    nonswe = df[df["benchmark"] != "swebench"].copy()
    table_nonswe = run(nonswe, "non_swebench")
    _print_table(table_nonswe)

    combined = pd.concat([
        table_all.assign(subset="all"),
        table_swe.assign(subset="swebench"),
        table_nonswe.assign(subset="non_swebench"),
    ])
    combined.to_csv(results_dir / "router_table.csv", index=False)
    combined.to_json(results_dir / "router_table.json", orient="records", indent=2)
    print(f"\nResults saved to {results_dir / 'router_table.csv'}")

    baseline_names = set(BASELINES.keys())
    baseline_rows = combined[combined["policy"].isin(baseline_names)]
    baseline_rows.to_csv(results_dir / "baseline_table.csv", index=False)
    baseline_rows.to_json(results_dir / "baseline_table.json", orient="records", indent=2)

    _write_readme(table_all, table_swe, results_dir)
    print(f"README.md updated from {results_dir / 'router_table.csv'}")


def _print_table(df: pd.DataFrame) -> None:
    fmt = (
        "{policy:<22s}  "
        "{step_pass_rate:>8.1%}  "
        "{traj_pass_rate:>8.1%}  "
        "{exact_match:>8.1%}  "
        "{under_provision:>8.1%}  "
        "{cost_aware_usd:>10.4f}  "
        "{savings_aware_%:>8.1f}"
    )
    header = (
        f"{'Policy':<22s}  "
        f"{'StepPass':>8s}  "
        f"{'TrajPass':>8s}  "
        f"{'Exact':>8s}  "
        f"{'UnderPr':>8s}  "
        f"{'Cost(aw)':>10s}  "
        f"{'Sav%':>8s}"
    )
    print(header)
    print("-" * len(header))
    for _, row in df.iterrows():
        vals = row.to_dict()
        for k in ("savings_ignored_%", "savings_aware_%"):
            if pd.isna(vals.get(k, 0)):
                vals[k] = 0.0
        print(fmt.format(**vals))


def _readme_intro() -> list[str]:
    """Plain-language opening, with every number read from results/."""
    table = pd.read_csv("results/confidence_table.csv").set_index(["subset", "policy"])
    passed, saved = table["tasks_passed_%"], table["cost_saved_%"]
    live = pd.read_csv("results/live/live_summary.csv").set_index("model")["exact_call_%"]
    lat = pd.read_csv("results/live/live_switch_latency.csv")
    slower = lat[(lat["model"] == "14B") & (lat["context_tokens"] == 4000)]["times_slower"].iloc[0]
    race = pd.read_csv("results/race/race_summary.csv").set_index("strategy")
    small = "Haiku first, then Sonnet"
    first, careful, rule = ("all", "lgbm"), ("all", "lgbm_careful"), ("all", "workload_only")
    return [
        "# agent-step-router",
        "",
        "**Can AI agents send easy steps to a cheaper model without failing the task?**",
        "",
        "AI agents finish a job in many small steps, and using the biggest model for every step",
        "is expensive. This project trains a router that picks a model for each step, compares it",
        "with simple rules, and runs three real models to measure what switching costs.",
        "",
        "**[Try the live demo](https://agent-step-router.streamlit.app/)** (no login or API key)",
        "",
        "![Demo: guess which Claude model solves a task, then watch the replay](docs/demo.gif)",
        "",
        "## What I found",
        "",
        f"- **Start small, move up when the tests fail.** On five coding tasks, Haiku solved "
        f"{race.loc['Always Haiku 5.5', 'solved']} and Sonnet all {race.loc[small, 'tasks']}. "
        f"Trying Haiku first and Sonnet only after a failure also solves all of them, for "
        f"{1 - race.loc[small, 'cost_usd'] / race.loc['Always Sonnet 5.6', 'cost_usd']:.0%} less "
        "than always using Sonnet. It is a small sample.",
        f"- **Being careful pays off.** My first router passed {passed[first]:.0f}% of tasks. "
        f"Sending doubtful steps to a stronger model raised that to {passed[careful]:.0f}%, while "
        f"still saving {saved[careful]:.0f}% of the cost.",
        f"- **A simple rule is just as good.** One fixed model per task type passes "
        f"{passed[rule]:.0f}% and saves {saved[rule]:.0f}%, because almost all hard steps in this "
        "benchmark are coding steps.",
        f"- **Switching models is slow.** The new model must read the whole conversation again: "
        f"about {slower:.0f}x slower for the next step at 4,000 tokens.",
        f"- **Small models are weaker.** The 3B model chose exactly the expected action in "
        f"{live['3B']:.0f}% of steps, the 14B model in {live['14B']:.0f}%.",
        "",
        "Savings are estimates from benchmark prices, compared with always using the strongest",
        "model.",
        "",
        "## Try it on your own work",
        "",
        "[`switchcheck`](switchcheck/) is a small command-line tool for Claude Code users. It",
        "shows whether past model switches saved money, compares models on your own tasks",
        "and tests, and suggests a model from those results.",
    ]


def _write_readme(table_all: pd.DataFrame, table_swe: pd.DataFrame, results_dir: Path) -> None:
    """Generate README.md with results tables from results/ data."""
    lines = [*_readme_intro(), "", "## How it works", ""]
    lines += [
        "A LightGBM classifier reads five simple clues from the messages (length, tool calls,",
        "task words, code, step number) and predicts the cheapest model tier that is strong",
        "enough. The careful version moves up a tier when it is unsure. A switching-aware policy",
        "avoids changes that cost more than they save.",
        "",
        "![Cost vs Quality](results/main_chart.png)",
        "",
    ]

    lines.append("## Results")
    lines.append("")
    lines.append("All numbers come from scripts in `scripts/` writing to `results/`.")
    lines.append("")
    lines.extend(race_section())
    lines.extend(confidence_section())
    lines.append("### All policies, single split")
    lines.append("")
    lines.append("5-fold trajectory-grouped CV (stratified by workload).")
    lines.append("Mean \u00b1 std across folds.")
    lines.append("Savings are % of always-high cost.")
    lines.append("")
    lines.append("#### All workloads")
    lines.append("")
    lines.extend(_markdown_table(table_all))
    lines.append("")
    lines.append("#### SWE-bench only")
    lines.append("")
    lines.extend(_markdown_table(table_swe))
    lines.append("")
    lines.append("### Switching cost")
    lines.append("")
    lines.append("The switching-aware policy suppresses tier downgrades when the cache-reload")
    lines.append("cost exceeds the expected saving over the next *h* steps. The chart below")
    lines.append("(generated by `scripts/sweep_switching.py`) shows the break-even horizon")
    lines.append("for each tier pair, with reference lines from actual consecutive non-high")
    lines.append("run lengths in the dataset (median 1, p90 2, max 8 steps).")
    lines.append("")
    lines.append("![Where routing stops paying off](results/switching_chart.png)")
    lines.append("")
    lines.append("At small context lengths (< 3k tokens, the dataset median), switching pays")
    lines.append("off after just 1\u20132 steps. At larger contexts (> 50k tokens), the break-even")
    lines.append("horizon exceeds the longest actual run, so switching never saves money.")
    lines.append("")

    lines.extend(readme_section())

    lines.append("## Quick start")
    lines.append("")
    lines.append("```bash")
    lines.append("git clone https://github.com/rshambhavipillai/agent-step-router")
    lines.append("cd agent-step-router")
    lines.append("git clone --depth 1 https://github.com/CommonstackAI/TwinRouterBench")
    lines.append("pip install -e ./TwinRouterBench && pip install -e .")
    lines.append("python scripts/run_confidence.py      # careful router vs simple rule")
    lines.append("python scripts/run_static.py          # all policies, writes this README")
    lines.append("python scripts/export_playground.py   # decisions for the demo")
    lines.append("python scripts/analyze_race.py        # three Claude models on coding tasks")
    lines.append("python scripts/generate_chart.py      # main chart")
    lines.append("python scripts/run_live.py --dry-run   # live pipeline (mock tokens)")
    lines.append("```")
    lines.append("")
    lines.append("### Demo")
    lines.append("")
    lines.append("Replay saved runs interactively with no API key:")
    lines.append("")
    lines.append("```bash")
    lines.append('pip install -e ".[demo]"')
    lines.append("streamlit run demo/app.py")
    lines.append("```")
    lines.append("")
    lines.append("### Real model runs on Kaggle")
    lines.append("")
    lines.append("Import `notebooks/kaggle_live_run.ipynb` into Kaggle, choose GPU T4 x2, turn")
    lines.append("Internet on, then use Save Version > Save & Run All. It took several hours.")
    lines.append("")
    lines.append("## Limitations")
    lines.append("")
    lines.append("- 970 labelled steps from TwinRouterBench; swebench dominates the high tier.")
    lines.append("- Static token counts approximated (chars // 4); output is a fixed 500.")
    lines.append("- Mid and mid_high tiers share the same 7B model (3 models for 4 tiers).")
    lines.append("- The router reads simple clues, not meaning, and only ties with a simple rule.")
    lines.append("- Real runs cover only tool-calling steps and score agreement with a reference.")
    lines.append("- Evaluated on one dataset; production routing needs domain calibration.")
    lines.append("")
    lines.append("## References")
    lines.append("")
    lines.append("- [AgentRouter](https://arxiv.org/abs/2609.22951)")
    lines.append("- [TwinRouterBench](https://arxiv.org/abs/2605.18859)")
    lines.append("- [TurnCost (cache-aware cost)](https://arxiv.org/abs/2610.15093)")
    lines.append("- [RouteMatrix (shuffled control)](https://arxiv.org/abs/2612.09311)")
    lines.append("")

    readme_path = Path("README.md")
    readme_path.write_text("\n".join(lines), encoding="utf-8")


def _markdown_table(df: pd.DataFrame) -> list[str]:
    """Format a results DataFrame as a Markdown table with mean \u00b1 std."""
    rows = [
        "| Policy | StepPass | TrajPass | Exact | Cost(aw) | Savings |",
        "|--------|----------|----------|-------|----------|---------|",
    ]
    for _, r in df.iterrows():
        name = r["policy"]
        spr = f"{r['step_pass_rate'] * 100:.1f}"
        tpr = f"{r['traj_pass_rate'] * 100:.1f}"
        em = f"{r['exact_match'] * 100:.1f}"

        spr_std = r.get("step_pass_rate_std", 0)
        tpr_std = r.get("traj_pass_rate_std", 0)
        em_std = r.get("exact_match_std", 0)
        if spr_std and not pd.isna(spr_std):
            spr = f"{spr}\u00b1{spr_std * 100:.1f}"
        if tpr_std and not pd.isna(tpr_std):
            tpr = f"{tpr}\u00b1{tpr_std * 100:.1f}"
        if em_std and not pd.isna(em_std):
            em = f"{em}\u00b1{em_std * 100:.1f}"

        cost_aw = f"${r['cost_aware_usd']:.2f}"
        sav = r.get("savings_aware_%", 0.0)
        if pd.isna(sav):
            sav = 0.0
        sav_str = f"{sav:.1f}%"

        rows.append(f"| {name} | {spr} | {tpr} | {em} | {cost_aw} | {sav_str} |")
    return rows


if __name__ == "__main__":
    main()
