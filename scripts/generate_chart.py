"""Generate the main cost-vs-quality chart for the README.

Reads results/router_table.csv, plots cost (cache-aware) vs trajectory pass
rate for key policies, saves to results/main_chart.png.

Usage: python scripts/generate_chart.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd

RESULTS_DIR = Path("results")

SHOW_POLICIES = {
    "always_high": ("Always-High (baseline)", "s", "#d62728"),
    "always_low": ("Always-Low", "v", "#ff7f0e"),
    "oracle": ("Oracle", "*", "#2ca02c"),
    "random": ("Random", "P", "#7f7f7f"),
    "workload_only": ("Workload-Only", "D", "#9467bd"),
    "lgbm": ("LightGBM Router", "o", "#1f77b4"),
    "lgbm_switch_h5": ("Router + Switch (h=5)", "^", "#17becf"),
    "lgbm_shuffled": ("Shuffled Control", "X", "#bcbd22"),
}

LABEL_OFFSETS: dict[str, tuple[int, int]] = {
    "always_high": (-12, -16),
    "always_low": (8, -4),
    "oracle": (8, -10),
    "random": (8, 5),
    "workload_only": (-80, 8),
    "lgbm": (8, 6),
    "lgbm_switch_h5": (8, -12),
    "lgbm_shuffled": (8, 5),
}


def generate_chart(csv_path: Path, out_path: Path) -> None:
    """Read results CSV and produce the scatter chart."""
    df = pd.read_csv(csv_path)
    df_all = df[df["subset"] == "all"].copy()

    fig, ax = plt.subplots(figsize=(9, 5.5))

    for _, row in df_all.iterrows():
        name = row["policy"]
        if name not in SHOW_POLICIES:
            continue
        cost = row["cost_aware_usd"]
        tpr = row["traj_pass_rate"] * 100
        label, marker, color = SHOW_POLICIES[name]
        ax.scatter(
            cost, tpr,
            marker=marker, s=130, c=color,
            edgecolors="black", linewidths=0.5, zorder=3,
        )
        ox, oy = LABEL_OFFSETS.get(name, (8, 0))
        ax.annotate(
            label, (cost, tpr),
            textcoords="offset points", xytext=(ox, oy),
            fontsize=8.5, color=color, fontweight="bold",
        )

    ax.set_xlabel("Estimated Cost (USD, cache-aware)", fontsize=11)
    ax.set_ylabel("Trajectory Pass Rate (%)", fontsize=11)
    ax.set_title("Cost vs Quality: Routing Policies on TwinRouterBench", fontsize=13)
    ax.set_ylim(74, 103)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    csv_path = RESULTS_DIR / "router_table.csv"
    if not csv_path.exists():
        print(f"Run scripts/run_static.py first to generate {csv_path}")
        sys.exit(1)

    out_path = RESULTS_DIR / "main_chart.png"
    generate_chart(csv_path, out_path)
    print(f"Chart saved to {out_path}")


if __name__ == "__main__":
    main()
