"""Sweep context_length to show where routing stops paying off.

Plots break-even horizon h (minimum consecutive cheap steps needed to justify
a tier switch) vs context length. Reference lines show actual run lengths from
the dataset. When break-even h exceeds the longest actual run, switching never
pays off.

Generates results/switching_chart.png and results/switching_sweep.csv.

Usage: python scripts/sweep_switching.py
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.eval.data import load_question_bank
from src.router.cost import per_step_saving, round_trip_switch_cost

CONTEXT_LENGTHS = np.geomspace(500, 200_000, num=50).astype(int)

TIER_PAIRS = [
    ("high", "low"),
    ("high", "mid"),
    ("high", "mid_high"),
]


def _breakeven_h(from_tier: str, to_tier: str, context_tokens: int) -> float:
    """Minimum h for a switch to pay off. Returns inf when saving <= 0."""
    saving = per_step_saving(from_tier, to_tier, context_tokens)
    if saving <= 0:
        return float("inf")
    rt_cost = round_trip_switch_cost(from_tier, to_tier, context_tokens)
    return rt_cost / saving


def _consecutive_run_stats(df: pd.DataFrame) -> dict[str, int]:
    """Compute consecutive non-high run lengths from the dataset."""
    trajs: dict[tuple, list[int]] = defaultdict(list)
    for _, row in df.iterrows():
        key = (row["benchmark"], row["instance_id"])
        trajs[key].append(int(row["target_tier_id"]))

    runs: list[int] = []
    for tiers in trajs.values():
        run = 0
        for t in tiers:
            if t < 3:
                run += 1
            else:
                if run > 0:
                    runs.append(run)
                run = 0
        if run > 0:
            runs.append(run)

    if not runs:
        return {"median": 0, "p90": 0, "max": 0}
    a = np.array(runs)
    return {
        "median": int(np.median(a)),
        "p90": int(np.percentile(a, 90)),
        "max": int(a.max()),
    }


def main() -> None:
    print("Loading question bank...")
    df = load_question_bank()

    run_stats = _consecutive_run_stats(df)
    print(f"  Consecutive non-high runs: median={run_stats['median']}, "
          f"p90={run_stats['p90']}, max={run_stats['max']}")

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    rows = []
    for ctx in CONTEXT_LENGTHS:
        for from_tier, to_tier in TIER_PAIRS:
            h = _breakeven_h(from_tier, to_tier, int(ctx))
            rows.append({
                "context_tokens": int(ctx),
                "from_tier": from_tier,
                "to_tier": to_tier,
                "breakeven_h": h,
            })

    sweep_df = pd.DataFrame(rows)
    sweep_df.to_csv(results_dir / "switching_sweep.csv", index=False)
    print(f"Sweep data saved to {results_dir / 'switching_sweep.csv'}")

    _plot(sweep_df, run_stats, results_dir)
    print(f"Chart saved to {results_dir / 'switching_chart.png'}")


def _plot(
    sweep_df: pd.DataFrame,
    run_stats: dict[str, int],
    results_dir: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))

    colors = {"low": "#2196F3", "mid": "#FF9800", "mid_high": "#9C27B0"}
    for from_tier, to_tier in TIER_PAIRS:
        sub = sweep_df[(sweep_df["from_tier"] == from_tier) & (sweep_df["to_tier"] == to_tier)]
        label = f"{from_tier} \u2192 {to_tier}"
        ax.plot(
            sub["context_tokens"],
            sub["breakeven_h"],
            "-",
            color=colors[to_tier],
            linewidth=2,
            label=label,
        )

    ax.axhline(
        run_stats["max"],
        color="red",
        linestyle="--",
        linewidth=1.5,
        label=f"max consecutive run ({run_stats['max']} steps)",
    )
    ax.axhline(
        run_stats["p90"],
        color="orange",
        linestyle="--",
        linewidth=1.5,
        label=f"p90 consecutive run ({run_stats['p90']} steps)",
    )
    ax.axhline(
        run_stats["median"],
        color="gray",
        linestyle=":",
        linewidth=1,
        label=f"median consecutive run ({run_stats['median']} step)",
    )

    ax.set_xscale("log")
    ax.set_xlabel("Context length (tokens)")
    ax.set_ylabel("Break-even horizon h (steps)")
    ax.set_title("Where routing stops paying off")
    ax.set_ylim(0, 20)
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.3)

    ax.annotate(
        "above the line = switching\nnever pays off",
        xy=(0.75, 0.85),
        xycoords="axes fraction",
        fontsize=9,
        color="red",
        alpha=0.8,
    )

    fig.tight_layout()
    fig.savefig(results_dir / "switching_chart.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
