"""Summarise the real model runs saved by notebooks/kaggle_live_run.ipynb.

Usage: python scripts/analyze_live.py

Reads results/live/live_steps.jsonl and writes results/live/live_summary.csv.
Many BFCL tasks come in a "base" and a "long_context" version of the same
scenario, so confidence intervals are bootstrapped over scenarios, not tasks.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

LIVE_DIR = Path("results/live")
MODELS = ["3B", "7B", "14B"]
METRICS = ["right_tool", "exact_call"]


def load_steps(path: Path) -> pd.DataFrame:
    """Return the steps that every model completed, one row per (model, step)."""
    with path.open(encoding="utf-8") as f:
        df = pd.DataFrame([json.loads(line) for line in f if line.strip()])
    df = df[df["status"] == "ok"].copy()
    complete = df.groupby(["task", "step"])["model"].transform("nunique") == len(MODELS)
    df = df[complete]
    df["scenario"] = df["task"].str.rsplit("_", n=1).str[1]
    df[METRICS] = df[METRICS].astype(float)
    return df


def bootstrap_ci(
    values: pd.Series, groups: pd.Series, n_boot: int = 10_000, seed: int = 42
) -> tuple[float, float]:
    """95% interval for the mean, resampling whole groups."""
    g = values.groupby(groups.to_numpy()).agg(["sum", "count"]).to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(g), (n_boot, len(g)))
    means = g[idx, 0].sum(axis=1) / g[idx, 1].sum(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """Agreement with the reference per model, and the paired gap to 14B."""
    keys = ["task", "step"]
    largest = df[df["model"] == "14B"].set_index(keys)
    rows = []
    for model in MODELS:
        m = df[df["model"] == model].set_index(keys)
        row: dict[str, object] = {
            "model": model,
            "steps": len(m),
            "scenarios": m["scenario"].nunique(),
        }
        for metric in METRICS:
            lo, hi = bootstrap_ci(m[metric], m["scenario"])
            gap = m[metric] - largest[metric].reindex(m.index)
            gap_lo, gap_hi = bootstrap_ci(gap, m["scenario"])
            row |= {
                f"{metric}_%": 100 * m[metric].mean(),
                f"{metric}_lo": 100 * lo,
                f"{metric}_hi": 100 * hi,
                f"{metric}_gap": 100 * gap.mean(),
                f"{metric}_gap_lo": 100 * gap_lo,
                f"{metric}_gap_hi": 100 * gap_hi,
            }
        rows.append(row)
    return pd.DataFrame(rows).round(1)


def readme_section(live_dir: Path = LIVE_DIR) -> list[str]:
    """README lines for the real runs, with every number read from the saved files."""
    summary_path = live_dir / "live_summary.csv"
    if not summary_path.exists():
        return []
    s = pd.read_csv(summary_path)
    lat = pd.read_csv(live_dir / "live_switch_latency.csv")
    meta = json.loads((live_dir / "live_meta.json").read_text(encoding="utf-8"))
    skipped = meta["scorable_steps"] - meta["compared_steps"]

    def rate(r: pd.Series, m: str) -> str:
        return f"{r[f'{m}_%']:.1f} [{r[f'{m}_lo']:.1f}, {r[f'{m}_hi']:.1f}]"

    def gap(r: pd.Series) -> str:
        if r["model"] == "14B":
            return "\u2014"
        g = "exact_call_gap"
        return f"{r[g]:+.1f} [{r[f'{g}_lo']:+.1f}, {r[f'{g}_hi']:+.1f}]"

    lines = [
        "### Real model runs",
        "",
        f"Three 4-bit Qwen2.5-Instruct models answered the same {meta['compared_steps']} recorded",
        f"BFCL tool-calling steps on Kaggle ({meta['gpu']} x2). Each answer is compared with the",
        "tool call the reference agent made. This measures agreement with one reference, not task",
        "success: a different but valid call counts as wrong.",
        "",
        "| Model | Same tool % | Same tool and arguments % | Gap to 14B (points) |",
        "|-------|-------------|---------------------------|---------------------|",
    ]
    lines += [
        f"| {r['model']} | {rate(r, 'right_tool')} | {rate(r, 'exact_call')} | {gap(r)} |"
        for _, r in s.iterrows()
    ]
    lines += [
        "",
        "Brackets are 95% bootstrap intervals over scenarios. The router chose the `low` tier for",
        "every one of these steps, so here it is identical to always using the smallest model.",
        "",
        "**Time cost of a switch.** After a switch the new model must read the full context again.",
        "Slowdown of the next step compared with a warm cache (200 new tokens):",
        "",
        "| Context (tokens) | " + " | ".join(MODELS) + " |",
        "|---" * (len(MODELS) + 1) + "|",
    ]
    table = lat.pivot(index="context_tokens", columns="model", values="times_slower")
    lines += [
        f"| {ctx:,} | " + " | ".join(f"{row[m]:.1f}x" for m in MODELS) + " |"
        for ctx, row in table.iterrows()
    ]
    lines += [
        "",
        "![Extra seconds after a model switch](results/live/live_switch_latency.png)",
        "",
        "Absolute times are slow because of the free GPUs; the ratios are the useful part.",
        f"{skipped} steps over {meta['max_prompt_tokens']:,} tokens were skipped for all models.",
        "Reproduce with `notebooks/kaggle_live_run.ipynb`, then `python scripts/analyze_live.py`.",
        "",
    ]
    return lines


def main() -> None:
    summary = summarise(load_steps(LIVE_DIR / "live_steps.jsonl"))
    out = LIVE_DIR / "live_summary.csv"
    summary.to_csv(out, index=False)
    print(summary.T.to_string(header=False))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
