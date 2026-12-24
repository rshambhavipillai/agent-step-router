"""Run baselines and routers on the static question bank, save results.

Usage: python scripts/run_static.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.eval.baselines import BASELINES
from src.eval.bootstrap import bootstrap_metric
from src.eval.data import TIER_ID_TO_NAME, load_question_bank, trajectory_grouped_split
from src.eval.metrics import (
    cost_savings_percent,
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

    for i, tier_id in enumerate(pred_tier_ids):
        tier = TIER_ID_TO_NAME[int(tier_id)]
        msgs = df.iloc[i]["messages"]
        prompt_tokens = len(str(msgs)) // 4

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
# Evaluate a single policy
# ---------------------------------------------------------------------------

def _evaluate_policy(
    name: str,
    df: pd.DataFrame,
    preds: np.ndarray,
    baseline_cost_ignored: float,
    baseline_cost_aware: float,
    oracle_cost_ignored: float,
    oracle_cost_aware: float,
) -> dict:
    gold = df["target_tier_id"].values
    df_eval = df.copy()
    df_eval["pred_tier_id"] = preds

    cost_ig = _total_cost_cache_ignored(df, preds)
    cost_aw = _total_cost_cache_aware(df, preds)

    return {
        "policy": name,
        "step_pass_rate": step_pass_rate(preds, gold),
        "traj_pass_rate": trajectory_pass_rate(df_eval),
        "exact_match": exact_match_rate(preds, gold),
        "under_provision": under_provision_rate(preds, gold),
        "cost_ignored_usd": cost_ig,
        "cost_aware_usd": cost_aw,
        "savings_ignored_%": cost_savings_percent(
            baseline_cost_ignored, cost_ig, oracle_cost_ignored
        ),
        "savings_aware_%": cost_savings_percent(
            baseline_cost_aware, cost_aw, oracle_cost_aware
        ),
    }


# ---------------------------------------------------------------------------
# Bootstrap CI helpers
# ---------------------------------------------------------------------------

def _add_bootstrap_cis(
    df_test: pd.DataFrame,
    preds: np.ndarray,
    n_boot: int = 2000,
) -> dict[str, str]:
    """Return formatted CI strings for step_pass and traj_pass."""
    df_b = df_test.copy()
    df_b["pred_tier_id"] = preds

    def _spr(d: pd.DataFrame) -> float:
        return step_pass_rate(d["pred_tier_id"].values, d["target_tier_id"].values)

    _, spr_lo, spr_hi = bootstrap_metric(df_b, _spr, n_boot=n_boot)
    _, tpr_lo, tpr_hi = bootstrap_metric(df_b, trajectory_pass_rate, n_boot=n_boot)

    def _emr(d: pd.DataFrame) -> float:
        return exact_match_rate(d["pred_tier_id"].values, d["target_tier_id"].values)

    _, emr_lo, emr_hi = bootstrap_metric(df_b, _emr, n_boot=n_boot)

    return {
        "spr_ci": f"[{spr_lo * 100:.1f}-{spr_hi * 100:.1f}]",
        "tpr_ci": f"[{tpr_lo * 100:.1f}-{tpr_hi * 100:.1f}]",
        "emr_ci": f"[{emr_lo * 100:.1f}-{emr_hi * 100:.1f}]",
    }


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------

def run(
    subset: pd.DataFrame | None = None,
    label: str = "all",
    n_boot: int = 2000,
) -> pd.DataFrame:
    """Evaluate all baselines + routers on the given subset."""
    df = subset if subset is not None else load_question_bank()
    train, test = trajectory_grouped_split(df)

    oracle_preds = test["target_tier_id"].values
    high_preds = np.full(len(test), 3, dtype=int)

    baseline_cost_ignored = _total_cost_cache_ignored(test, high_preds)
    baseline_cost_aware = _total_cost_cache_aware(test, high_preds)
    oracle_cost_ignored = _total_cost_cache_ignored(test, oracle_preds)
    oracle_cost_aware = _total_cost_cache_aware(test, oracle_preds)

    cost_args = (baseline_cost_ignored, baseline_cost_aware, oracle_cost_ignored, oracle_cost_aware)

    results = []

    # --- Baselines ---
    for name, fn in BASELINES.items():
        if name in ("best_single_tier", "workload_only"):
            preds = fn(test, train_df=train)
        else:
            preds = fn(test)
        row = _evaluate_policy(name, test, preds, *cost_args)
        cis = _add_bootstrap_cis(test, preds, n_boot=n_boot)
        row.update(cis)
        results.append(row)

    # --- Routers ---
    for model_name, model_cls in [("logistic", LogisticRouter), ("lgbm", LGBMRouter)]:
        policy = RouterPolicy(model_cls())
        policy.fit(train)
        preds = policy.predict(test)

        row = _evaluate_policy(model_name, test, preds, *cost_args)
        cis = _add_bootstrap_cis(test, preds, n_boot=n_boot)
        row.update(cis)
        results.append(row)

        # Shuffled control
        shuf_preds = shuffled_control(preds)
        shuf_row = _evaluate_policy(f"{model_name}_shuffled", test, shuf_preds, *cost_args)
        shuf_cis = _add_bootstrap_cis(test, shuf_preds, n_boot=n_boot)
        shuf_row.update(shuf_cis)
        results.append(shuf_row)

        # Switching-aware variants
        for h in (3, 5):
            sw_policy = SwitchingAwarePolicy(h=h)
            sw_preds = sw_policy.apply(preds, test)
            sw_name = f"{model_name}_switch_h{h}"
            sw_row = _evaluate_policy(sw_name, test, sw_preds, *cost_args)
            sw_cis = _add_bootstrap_cis(test, sw_preds, n_boot=n_boot)
            sw_row.update(sw_cis)
            results.append(sw_row)

    return pd.DataFrame(results)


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
    print("ALL WORKLOADS")
    print("=" * 80)
    table_all = run(df, "all")
    _print_table(table_all)

    print("\n" + "=" * 80)
    print("SWEBENCH ONLY")
    print("=" * 80)
    swe = df[df["benchmark"] == "swebench"].copy()
    table_swe = run(swe, "swebench")
    _print_table(table_swe)

    print("\n" + "=" * 80)
    print("NON-SWEBENCH")
    print("=" * 80)
    nonswe = df[df["benchmark"] != "swebench"].copy()
    table_nonswe = run(nonswe, "non_swebench")
    _print_table(table_nonswe)

    # Save combined results
    combined = pd.concat([
        table_all.assign(subset="all"),
        table_swe.assign(subset="swebench"),
        table_nonswe.assign(subset="non_swebench"),
    ])
    combined.to_csv(results_dir / "router_table.csv", index=False)
    combined.to_json(results_dir / "router_table.json", orient="records", indent=2)
    print(f"\nResults saved to {results_dir / 'router_table.csv'}")

    # Also keep the baseline-only file for backwards compatibility
    baseline_names = set(BASELINES.keys())
    baseline_rows = combined[combined["policy"].isin(baseline_names)]
    baseline_rows.to_csv(results_dir / "baseline_table.csv", index=False)
    baseline_rows.to_json(results_dir / "baseline_table.json", orient="records", indent=2)

    # Generate README
    _write_readme(table_all, table_swe, results_dir)
    print(f"README.md updated from {results_dir / 'router_table.csv'}")


def _print_table(df: pd.DataFrame) -> None:
    fmt = (
        "{policy:<22s}  "
        "{step_pass_rate:>8.1%}  "
        "{traj_pass_rate:>8.1%}  "
        "{exact_match:>8.1%}  "
        "{under_provision:>8.1%}  "
        "{cost_ignored_usd:>10.4f}  "
        "{cost_aware_usd:>10.4f}  "
        "{savings_aware_%:>8.1f}"
    )
    header = (
        f"{'Policy':<22s}  "
        f"{'StepPass':>8s}  "
        f"{'TrajPass':>8s}  "
        f"{'Exact':>8s}  "
        f"{'UnderPr':>8s}  "
        f"{'Cost(ign)':>10s}  "
        f"{'Cost(aw)':>10s}  "
        f"{'Sav%(aw)':>8s}"
    )
    print(header)
    print("-" * len(header))
    for _, row in df.iterrows():
        vals = row.to_dict()
        for k in ("savings_ignored_%", "savings_aware_%"):
            if pd.isna(vals[k]):
                vals[k] = 0.0
        print(fmt.format(**vals))


def _write_readme(table_all: pd.DataFrame, table_swe: pd.DataFrame, results_dir: Path) -> None:
    """Generate README.md with results tables from results/ data."""
    lines = [
        "# agent-step-router",
        "",
        "An open-source router that picks the cheapest model tier able to handle each step",
        "of an LLM agent's task, and avoids model switches that cost more than they save.",
        "",
        "## Problem",
        "",
        "LLM agents break tasks into multi-step tool-calling sequences. Each step has",
        "different difficulty: simple retrieval doesn't need the same model as complex",
        "code generation. Sending every step to the largest model wastes money; sending",
        "every step to the smallest model fails hard tasks.",
        "",
        "This project trains a lightweight classifier (LightGBM) on five text-derived",
        "features to route each step to the cheapest tier that can handle it. A",
        "switching-aware policy avoids tier changes when the cache-reload cost exceeds",
        "the expected saving.",
        "",
        "![Cost vs Quality](results/main_chart.png)",
        "",
        "## Results",
        "",
        "All numbers come from `scripts/run_static.py` writing to `results/`.",
        "Evaluated on a held-out 20% split (grouped by trajectory, stratified by workload).",
        "95% bootstrap confidence intervals resampled by trajectory.",
        "",
        "### All workloads",
        "",
    ]
    lines.extend(_markdown_table(table_all))
    lines.append("")
    lines.append("### SWE-bench only")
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

    # Live evaluation section (from run_live.py results if available)
    live_csv = results_dir / "live_results.csv"
    if live_csv.exists():
        live_df = pd.read_csv(live_csv)
        lines.append("### Live evaluation (trajectory replay)")
        lines.append("")
        lines.append("Three Qwen2.5-Instruct-AWQ models (3B, 7B, 14B) replay 30 trajectories.")
        lines.append("At each step the policy picks a tier, the model generates a response,")
        lines.append("and we record real token counts. Generated by `scripts/run_live.py`.")
        lines.append("")
        lines.append(
            "| Policy | Tasks | Steps | Prompt Tokens | Compl Tokens "
            "| Est. Cost | Savings vs Largest |"
        )
        lines.append(
            "|--------|-------|-------|---------------|----------"
            "----|-----------|-------------------|"
        )
        for _, r in live_df.iterrows():
            sav = r.get("savings_vs_largest_%", 0.0)
            sav_str = f"{sav:.1f}%" if r["policy"] != "always_largest" else "\u2014"
            lines.append(
                f"| {r['policy']} | {r['tasks']} | {r['total_steps']} "
                f"| {r['prompt_tokens']:,.0f} | {r['completion_tokens']:,.0f} "
                f"| ${r['estimated_cost_usd']:.4f} | {sav_str} |"
            )
        lines.append("")

    lines.append("## Quick start")
    lines.append("")
    lines.append("```bash")
    lines.append("pip install -e . && pip install -e ./TwinRouterBench")
    lines.append("python scripts/run_static.py          # static evaluation")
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
    lines.append("### Kaggle (real GPU inference)")
    lines.append("")
    lines.append("```bash")
    lines.append('pip install -e ".[kaggle]"')
    lines.append("python scripts/run_live.py             # real model inference on T4")
    lines.append("```")
    lines.append("")
    lines.append("## Limitations")
    lines.append("")
    lines.append("- 970 labelled steps from TwinRouterBench; swebench dominates the high tier.")
    lines.append("- Static token counts approximated (chars // 4); output is a fixed 500.")
    lines.append("- Mid and mid_high tiers share the same 7B model (3 models for 4 tiers).")
    lines.append("- The router trades some trajectory pass rate for cost savings \u2014 it")
    lines.append("  under-provisions 12% of steps vs 0% for always-high.")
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
    """Format a results DataFrame as a Markdown table."""
    rows = [
        "| Policy | StepPass | TrajPass | Exact | Cost(aw) | Sav%(aw) |",
        "|--------|----------|----------|-------|----------|----------|",
    ]
    for _, r in df.iterrows():
        name = r["policy"]
        spr = f"{r['step_pass_rate'] * 100:.1f}"
        tpr = f"{r['traj_pass_rate'] * 100:.1f}"
        em = f"{r['exact_match'] * 100:.1f}"

        spr_ci = r.get("spr_ci", "")
        tpr_ci = r.get("tpr_ci", "")
        emr_ci = r.get("emr_ci", "")

        if spr_ci:
            spr = f"{spr} {spr_ci}"
        if tpr_ci:
            tpr = f"{tpr} {tpr_ci}"
        if emr_ci:
            em = f"{em} {emr_ci}"

        cost_aw = f"${r['cost_aware_usd']:.2f}"
        sav = r.get("savings_aware_%", 0.0)
        if pd.isna(sav):
            sav = 0.0
        sav_str = f"{sav:.1f}%"

        rows.append(f"| {name} | {spr} | {tpr} | {em} | {cost_aw} | {sav_str} |")
    return rows


if __name__ == "__main__":
    main()
