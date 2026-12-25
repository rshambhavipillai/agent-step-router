"""Streamlit demo: explore the saved agent-step-router results. No API key needed.

Usage: streamlit run demo/app.py

Everything shown is read from results/. No model is called while the app runs.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
REPO_URL = "https://github.com/rshambhavipillai/agent-step-router"
MODELS = ["3B", "7B", "14B"]
POLICY_NAMES = {
    "always_high": "Always strongest tier",
    "always_low": "Always cheapest tier",
    "random": "Random tier",
    "workload_only": "Task type only",
    "oracle": "Oracle (best possible)",
    "lgbm": "Router (LightGBM)",
    "lgbm_shuffled": "Router, choices shuffled",
    "lgbm_switch_h5": "Router, switching-aware",
}

# ---------------------------------------------------------------------------
# Data loading (testable without Streamlit)
# ---------------------------------------------------------------------------


def load_live_steps(path: Path | None = None) -> pd.DataFrame:
    """Return the real model answers, one row per (model, step) that finished."""
    path = path or RESULTS_DIR / "live" / "live_steps.jsonl"
    with path.open(encoding="utf-8") as f:
        df = pd.DataFrame([json.loads(line) for line in f if line.strip()])
    return df[df["status"] == "ok"].reset_index(drop=True)


def disagreements(steps: pd.DataFrame) -> pd.DataFrame:
    """Keep only the steps where some models matched the reference and others did not."""
    distinct = steps.groupby(["task", "step"])["exact_call"].transform("nunique")
    return steps[distinct > 1]


def first_example(steps: pd.DataFrame) -> tuple[str, int]:
    """First step that 14B matched and 3B missed, so the demo opens on a clear case."""
    wide = steps.pivot(index=["task", "step"], columns="model", values="exact_call").astype(bool)
    clear = wide[wide["14B"] & ~wide["3B"]]
    return (clear if len(clear) else wide).index[0]


def verdict(right_tool: bool, exact_call: bool) -> str:
    """Describe how an answer compares with the reference call."""
    if exact_call:
        return "Same tool, same arguments"
    if right_tool:
        return "Same tool, different arguments"
    return "Different tool or no valid call"


def format_reference(ref: list) -> str:
    """Show the reference tool calls as readable JSON."""
    calls = []
    for name, args in ref:
        calls.append({"name": name, "arguments": json.loads(args)})
    return json.dumps(calls, indent=2, ensure_ascii=False)


def load_policies(path: Path | None = None, subset: str = "all") -> pd.DataFrame:
    """Router and baseline results, in percent, with readable policy names."""
    df = pd.read_csv(path or RESULTS_DIR / "router_table.csv")
    df = df[(df["subset"] == subset) & df["policy"].isin(POLICY_NAMES)]
    return pd.DataFrame({
        "Policy": df["policy"].map(POLICY_NAMES),
        "Tasks fully passed (%)": (df["traj_pass_rate"] * 100).round(1),
        "Cost saved (%)": df["savings_aware_%"].round(1),
    }).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------


def show_models() -> None:
    """Tab 1: the three models' real answers, side by side."""
    import streamlit as st

    st.subheader("Is a small model good enough for tool calls?")
    summary = pd.read_csv(RESULTS_DIR / "live" / "live_summary.csv").set_index("model")
    st.write(
        f"Three Qwen2.5 models answered the same {summary['steps'].iloc[0]} recorded agent steps. "
        "This is how often each made exactly the same tool call as the reference agent."
    )
    for col, model in zip(st.columns(3), MODELS, strict=True):
        row = summary.loc[model]
        col.metric(f"{model} model", f"{row['exact_call_%']:.1f}%")
        col.caption(f"95% interval: {row['exact_call_lo']:.0f}\u2013{row['exact_call_hi']:.0f}%")
    st.caption(
        "This is agreement with one reference, not task success. "
        "A different but valid call counts as a mismatch."
    )

    st.markdown("#### Look at the real answers")
    steps = load_live_steps()
    if st.toggle("Only steps where the models disagree", value=True):
        steps = disagreements(steps)
    left, right = st.columns([2, 1])
    tasks = sorted(steps["task"].unique())
    task = left.selectbox("Task", tasks, index=tasks.index(first_example(steps)[0]))
    steps = steps[steps["task"] == task]
    numbers = sorted(steps["step"].unique())
    step = right.selectbox("Step", numbers, index=numbers.index(first_example(steps)[1]))
    steps = steps[steps["step"] == step].set_index("model")

    st.markdown("**Reference call**")
    st.code(format_reference(steps["ref"].iloc[0]), language="json", wrap_lines=True)
    for col, model in zip(st.columns(3), MODELS, strict=True):
        row = steps.loc[model]
        box = col.success if row["exact_call"] else col.warning if row["right_tool"] else col.error
        box(f"**{model}:** {verdict(row['right_tool'], row['exact_call'])}")
        col.code(row["reply"], language=None, wrap_lines=True)
        col.caption(f"{row['seconds']:.0f} s for {row['prompt_tokens']:,} prompt tokens")


def show_switching() -> None:
    """Tab 2: measured time to read the context again after a model switch."""
    import streamlit as st

    st.subheader("What does switching models cost?")
    st.write(
        "A model that already has the conversation in its cache only reads the new tokens. "
        "After a switch, the new model must read everything again."
    )
    lat = pd.read_csv(RESULTS_DIR / "live" / "live_switch_latency.csv")
    context = st.select_slider(
        "Conversation length (tokens)", sorted(lat["context_tokens"].unique()), value=4000,
        format_func=lambda n: f"{n:,}",
    )
    now = lat[lat["context_tokens"] == context].set_index("model")
    for col, model in zip(st.columns(3), MODELS, strict=True):
        row = now.loc[model]
        col.metric(f"Switching to {model}", f"{row['times_slower']:.0f}x slower")
        col.caption(f"{row['warm_s']:.1f} s if cached, {row['cold_s']:.0f} s after switching")
    chart = lat.pivot(index="context_tokens", columns="model", values="times_slower")[MODELS]
    st.line_chart(chart, x_label="Conversation length (tokens)", y_label="Times slower")
    st.caption(
        "Measured on free Kaggle T4 GPUs with 200 new tokens per step. "
        "The seconds depend on the hardware, so compare the ratios."
    )


def show_router() -> None:
    """Tab 3: the router against simple baselines on the labelled benchmark."""
    import streamlit as st

    st.subheader("Does the router beat simple rules?")
    df = load_policies().set_index("Policy")
    rule, router = df.loc["Task type only"], df.loc["Router (LightGBM)"]
    st.write(
        f"Not on quality. Looking only at the task type passes {rule.iloc[0]:.1f}% of tasks, "
        f"against {router.iloc[0]:.1f}% for the router. The router saves slightly more: "
        f"{router.iloc[1]:.1f}% against {rule.iloc[1]:.1f}%. In this benchmark, nearly all "
        "steps that need the strongest tier come from coding tasks."
    )
    df = df.sort_values("Tasks fully passed (%)", ascending=False).reset_index()
    st.dataframe(
        df.style.format(precision=1), hide_index=True, width="stretch",
    )
    st.caption(
        "970 labelled steps from TwinRouterBench, 5-fold cross-validation grouped by task. "
        "Savings are estimates from the benchmark's prices, relative to the strongest tier."
    )


def run_app() -> None:
    """Main Streamlit application."""
    import streamlit as st

    st.set_page_config(page_title="Agent Step Router", layout="wide")
    st.title("Agent Step Router")
    st.markdown(
        "AI agents work in many small steps. Can a router send each step to the cheapest model "
        f"that can handle it, and is switching worth it? [Code and method on GitHub]({REPO_URL})"
    )
    models, switching, router = st.tabs(["Compare models", "Cost of switching", "Router results"])
    with models:
        show_models()
    with switching:
        show_switching()
    with router:
        show_router()


if __name__ == "__main__":
    run_app()
