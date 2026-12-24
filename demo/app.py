"""Streamlit demo: replay saved agent-step-router runs with no API key.

Usage: streamlit run demo/app.py

All data comes from pre-computed results in results/. No GPU or model
downloads needed.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

# ---------------------------------------------------------------------------
# Data loading (testable without Streamlit)
# ---------------------------------------------------------------------------


def load_checkpoint(path: Path | str | None = None) -> list[dict]:
    """Load checkpoint JSONL into a list of records."""
    if path is None:
        for name in [
            "live_checkpoint.jsonl",
            "mock_live_checkpoint.jsonl",
            "live_checkpoint_dryrun.jsonl",
        ]:
            p = RESULTS_DIR / name
            if p.exists():
                path = p
                break
    if path is None:
        return []
    p = Path(path)
    if not p.exists():
        return []
    records: list[dict] = []
    with p.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def load_static_results(path: Path | str | None = None) -> pd.DataFrame:
    """Load router_table.csv."""
    if path is None:
        path = RESULTS_DIR / "router_table.csv"
    p = Path(path)
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p)


def checkpoint_to_summary(records: list[dict]) -> pd.DataFrame:
    """Aggregate checkpoint records into a per-policy summary."""
    if not records:
        return pd.DataFrame()
    rows = []
    for rec in records:
        rows.append({
            "task_key": rec["task_key"],
            "policy": rec["policy"],
            "steps": len(rec["steps"]),
            "prompt_tokens": rec["total_prompt_tokens"],
            "completion_tokens": rec["total_completion_tokens"],
            "cost_usd": rec["estimated_cost_usd"],
        })
    detail = pd.DataFrame(rows)
    summary = detail.groupby("policy").agg(
        tasks=("task_key", "nunique"),
        total_steps=("steps", "sum"),
        prompt_tokens=("prompt_tokens", "sum"),
        completion_tokens=("completion_tokens", "sum"),
        cost_usd=("cost_usd", "sum"),
    ).reset_index()
    return summary


def checkpoint_trajectory_detail(
    records: list[dict], task_key: str,
) -> pd.DataFrame:
    """Extract step-level detail for one trajectory, all policies side by side."""
    task_records = [r for r in records if r["task_key"] == task_key]
    if not task_records:
        return pd.DataFrame()

    all_steps = set()
    for rec in task_records:
        for s in rec["steps"]:
            all_steps.add(s["step_index"])

    rows = []
    for si in sorted(all_steps):
        row: dict = {"step": si}
        for rec in task_records:
            policy = rec["policy"]
            for s in rec["steps"]:
                if s["step_index"] == si:
                    row[f"{policy}_tier"] = s["tier"]
                    row[f"{policy}_cost"] = f"${s['estimated_cost_usd']:.4f}"
                    break
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------


def run_app() -> None:
    """Main Streamlit application."""
    import streamlit as st

    st.set_page_config(
        page_title="Agent Step Router",
        page_icon="\u2699\ufe0f",
        layout="wide",
    )

    st.title("Agent Step Router")
    st.markdown(
        "An open-source router that picks the cheapest model tier for each step "
        "of an LLM agent's task. All data below is pre-computed \u2014 no API key needed."
    )

    tab_overview, tab_replay = st.tabs(["Overview", "Trajectory Replay"])

    # --- Overview tab ---
    with tab_overview:
        st.header("Cost vs Quality")

        chart_path = RESULTS_DIR / "main_chart.png"
        if chart_path.exists():
            st.image(str(chart_path), use_container_width=True)
        else:
            st.info("Run `python scripts/generate_chart.py` to generate the chart.")

        st.header("Static Evaluation Results")
        static_df = load_static_results()
        if static_df.empty:
            st.warning("No static results found. Run `python scripts/run_static.py`.")
        else:
            all_df = static_df[static_df["subset"] == "all"].copy()
            display_cols = [
                "policy", "step_pass_rate", "traj_pass_rate",
                "exact_match", "cost_aware_usd", "savings_aware_%",
            ]
            show = all_df[[c for c in display_cols if c in all_df.columns]].copy()
            for col in ["step_pass_rate", "traj_pass_rate", "exact_match"]:
                if col in show.columns:
                    show[col] = (show[col] * 100).round(1).astype(str) + "%"
            if "cost_aware_usd" in show.columns:
                show["cost_aware_usd"] = "$" + show["cost_aware_usd"].round(2).astype(str)
            if "savings_aware_%" in show.columns:
                show["savings_aware_%"] = show["savings_aware_%"].round(1).astype(str) + "%"
            show.columns = [
                "Policy", "Step Pass", "Traj Pass",
                "Exact Match", "Cost (cache-aware)", "Savings %",
            ]
            st.dataframe(show, use_container_width=True, hide_index=True)

        st.header("Live Replay Summary")
        ckpt_records = load_checkpoint()
        if not ckpt_records:
            st.info("No replay checkpoint found. Run `python scripts/run_live.py --dry-run`.")
        else:
            summary = checkpoint_to_summary(ckpt_records)
            st.dataframe(summary, use_container_width=True, hide_index=True)

    # --- Trajectory replay tab ---
    with tab_replay:
        st.header("Step-by-Step Trajectory Replay")

        ckpt_records = load_checkpoint()
        if not ckpt_records:
            st.info("No replay data. Run `python scripts/run_live.py --dry-run`.")
            return

        task_keys = sorted({r["task_key"] for r in ckpt_records})
        selected = st.selectbox("Select trajectory", task_keys)

        if selected:
            detail = checkpoint_trajectory_detail(ckpt_records, selected)
            if detail.empty:
                st.warning("No data for this trajectory.")
            else:
                st.markdown(f"**{selected}** \u2014 {len(detail)} steps")

                st.subheader("Tier Assignments per Step")
                tier_cols = [c for c in detail.columns if c.endswith("_tier")]
                st.dataframe(
                    detail[["step"] + tier_cols],
                    use_container_width=True,
                    hide_index=True,
                )

                st.subheader("Cost per Step")
                cost_cols = [c for c in detail.columns if c.endswith("_cost")]
                st.dataframe(
                    detail[["step"] + cost_cols],
                    use_container_width=True,
                    hide_index=True,
                )

                st.subheader("Policy Cost Comparison")
                task_recs = [r for r in ckpt_records if r["task_key"] == selected]
                bar_data = pd.DataFrame([
                    {"Policy": r["policy"], "Cost (USD)": r["estimated_cost_usd"]}
                    for r in task_recs
                ])
                st.bar_chart(bar_data, x="Policy", y="Cost (USD)")


if __name__ == "__main__":
    run_app()
