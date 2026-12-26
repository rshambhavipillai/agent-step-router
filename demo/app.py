"""Streamlit demo: explore the saved agent-step-router results. No API key needed.

Usage: streamlit run demo/app.py

Everything shown is read from results/. No model is called while the app runs.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.router.features import output_format, reasoning_depth  # noqa: E402

RESULTS_DIR = ROOT / "results"
REPO_URL = "https://github.com/rshambhavipillai/agent-step-router"
MODELS = ["3B", "7B", "14B"]
SIZES = {"3B": "Small", "7B": "Medium", "14B": "Large"}
LABELS = {m: f"{size}: Qwen2.5 {m}" for m, size in SIZES.items()}
POLICY_NAMES = {
    "always_high": "Always strongest",
    "oracle": "Perfect choices",
    "lgbm_careful": "My improved router",
    "workload_only": "Simple rule",
    "random": "Random",
    "lgbm": "My first router",
    "always_low": "Always cheapest",
}
ASSISTANTS = {
    "tools": "Tool assistant", "meetings": "Meeting assistant", "coding": "Coding agent",
}
STAGES = {"start": "First step", "middle": "Steps 2 to 5", "late": "Step 6 or later"}
ROUTES = {
    "low": ("Small model", "The router is confident that the cheapest model is enough."),
    "mid": ("Medium model", "The router doubts the smallest model, so it goes one level up."),
    "mid_high": ("Medium-large model", "The router doubts the smaller models, so it goes up."),
    "high": ("Large model", "The router thinks only the strongest model is safe here."),
}
STARTER_TEXT = {
    "tools": "Cancel my flight and email me the receipt.",
    "meetings": "Summarise what the team decided about the budget.",
    "coding": "Fix the date error on the login page.",
}
# Plain-language text for each recorded coding task: title, description, lesson.
RACE = {
    "Work counted twice": (
        "The same work is counted twice",
        "A cost report adds up AI chats. When a chat is continued later, its new log starts with a "
        "copy of the old one, so the old part is paid for twice in the report. Fix it.",
        "The description was clear, so the smallest model was enough.",
    ),
    "Trip through several models": (
        "A detour is calculated wrongly",
        "Someone switches from Opus to Sonnet, then to Haiku, then back to Opus. The tool must "
        "compare this whole detour with never having switched.",
        "Haiku missed one rule: every change of model means reading the conversation again, also "
        "in the middle of the detour. Its answer looked right but gave the wrong amount.",
    ),
    "Results as JSON": (
        "Export the results for other programs",
        "Add an option that prints the report as clean data (JSON), with exact names, rounding "
        "and error messages.",
        "There were many small rules, but no hard idea. The smallest model followed them all.",
    ),
    "Cost of subagents": (
        "Some costs are missing",
        "An AI agent can start helper agents. Their costs are saved in two places, and some "
        "are in both. Add them to the report without counting anything double.",
        "Even with two sources to combine, the smallest model was enough.",
    ),
    "Honest confidence": (
        "Show how sure the tool is",
        "5 of 5 successes does not prove much. Show the uncertainty with a statistics formula, "
        "written like this: 100% (57-100%).",
        "Haiku got the formula right but wrote (57%-100%), with one % too many. It is a tiny "
        "mistake, but the tests are strict and count it as a failure.",
    ),
}
SECTIONS = ["Small models' mistakes", "Cost of switching", "Router vs simple rule",
            "How I tested it"]
WORK_DAYS = 22


@dataclass(frozen=True)
class Example:
    """A step worth showing, with a hand-written summary of each model's saved answer."""

    title: str
    task: str
    step: int
    expected: str
    takeaway: str
    summaries: dict[str, str]


EXAMPLES = [
    Example(
        "Buy shares", "multi_turn_base_110", 2,
        "Look up Apple's current share price before placing the order.",
        "The smaller models invented a price. The large one checked first.",
        {
            "3B": "Placed the order straight away, at a made-up price of $150.50.",
            "7B": "Placed the order straight away, at a made-up price of $182.50.",
            "14B": "Looked up the current price first.",
        },
    ),
    Example(
        "Cancel a trip", "multi_turn_base_183", 5,
        "Cancel the booking, using the booking number from earlier.",
        "All three got it right, so the small model was enough here. "
        "This is the kind of step a router should send to a cheap model.",
        {
            "3B": "Cancelled the right booking.",
            "7B": "Cancelled the right booking.",
            "14B": "Cancelled the right booking.",
        },
    ),
    Example(
        "Report a problem", "multi_turn_base_55", 3,
        "Create the ticket with the given title and text, at the highest priority (5).",
        "One wrong number matters: the small model gave an urgent ticket the lowest priority.",
        {
            "3B": "Created the ticket, but with priority 1, the lowest.",
            "7B": "Used the right priority, but rewrote the title and the text.",
            "14B": "Created the ticket exactly as asked.",
        },
    ),
    Example(
        "Compare two files", "multi_turn_long_context_2", 3,
        "Run a comparison of the two files.",
        "The small model made up the contents of a file instead of opening it.",
        {
            "3B": "Invented what the file might say and started writing that down.",
            "7B": "Opened only the first file.",
            "14B": "Compared the two files.",
        },
    ),
    Example(
        "Count words", "multi_turn_base_15", 4,
        "Count the lines, the words and the characters, one count at a time.",
        "Bigger is not always better: only the medium model got this one right.",
        {
            "3B": "Counted only the lines.",
            "7B": "Ran all three counts.",
            "14B": "Asked for all three at once, which this tool does not support.",
        },
    ),
]

# ---------------------------------------------------------------------------
# Data loading (testable without Streamlit)
# ---------------------------------------------------------------------------


def load_live_steps(path: Path | None = None) -> pd.DataFrame:
    """Return the real model answers, one row per (model, step) that finished."""
    path = path or RESULTS_DIR / "live" / "live_steps.jsonl"
    with path.open(encoding="utf-8") as f:
        df = pd.DataFrame([json.loads(line) for line in f if line.strip()])
    return df[df["status"] == "ok"].reset_index(drop=True)


def load_requests(path: Path | None = None) -> dict[tuple[str, int], str]:
    """Return what the user asked for at each step."""
    path = path or RESULTS_DIR / "live" / "live_requests.json"
    rows = json.loads(path.read_text(encoding="utf-8"))
    return {(r["task"], r["step"]): r["request"] for r in rows}


def verdict(right_tool: bool, exact_call: bool) -> str:
    """Describe how an answer compares with the reference call."""
    if exact_call:
        return "Matched the expected action"
    if right_tool:
        return "Right tool, different details"
    return "Different action"


def format_reference(ref: list) -> str:
    """Show the reference tool calls as readable JSON."""
    calls = []
    for name, args in ref:
        calls.append({"name": name, "arguments": json.loads(args)})
    return json.dumps(calls, indent=2, ensure_ascii=False)


def load_policies(path: Path | None = None, subset: str = "all") -> pd.DataFrame:
    """Router and baseline results, in percent, with readable policy names."""
    df = pd.read_csv(path or RESULTS_DIR / "confidence_table.csv")
    df = df[(df["subset"] == subset) & df["policy"].isin(POLICY_NAMES)]
    table = pd.DataFrame({
        "Approach": df["policy"].map(POLICY_NAMES),
        "Tasks passed (%)": df["tasks_passed_%"].round(1),
        "Cost saved (%)": df["cost_saved_%"].round(1),
    })
    return table.sort_values("Tasks passed (%)", ascending=False, ignore_index=True)


def route(text: str, assistant: str, stage: str, path: Path | None = None) -> pd.Series:
    """Look up the careful router's saved decision for a typical step plus this text."""
    grid = pd.read_csv(path or RESULTS_DIR / "playground.csv")
    grid = grid[(grid["assistant"] == assistant) & (grid["stage"] == stage)]
    message = [{"role": "user", "content": text}]
    words = min(reasoning_depth(message), grid["extra_words"].max())
    has_code = output_format(message, None)
    return grid[(grid["extra_words"] == words) & (grid["has_code"] == has_code)].iloc[0]


def race_page(records: list[dict]) -> str:
    """The race as one HTML page, with the recorded attempts built in."""
    tasks = []
    for name, (title, text, lesson) in RACE.items():
        own = [r for r in records if r["name"] == name]
        models = {r["alias"]: {k: r[k] for k in ("passed", "cost", "seconds", "diff")} for r in own}
        tasks.append({"title": title, "text": text, "lesson": lesson, "models": models})
    data = json.dumps(tasks).replace("</", "<\\/")  # keeps text from closing the script
    page = (ROOT / "demo" / "race.html").read_text(encoding="utf-8")
    return page.replace("/*DATA*/[]", data)


def monthly_costs(tasks_per_day: int, path: Path | None = None) -> pd.DataFrame:
    """Cost of a month of similar tasks for each strategy, from the average attempt."""
    df = pd.read_csv(path or RESULTS_DIR / "race" / "race_summary.csv")
    return pd.DataFrame({
        "Plan": df["strategy"],
        "Solved": [f"{s} of {t}" for s, t in zip(df["solved"], df["tasks"], strict=True)],
        "Cost per month": df["cost_usd"] / df["tasks"] * tasks_per_day * WORK_DAYS,
    })


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------


def show_race() -> None:
    """Tab 1: guess the cheapest model that solves a task, then watch the replay."""
    import streamlit as st

    records = json.loads((RESULTS_DIR / "race" / "harder_results.json").read_text("utf-8"))
    with st.container(border=True):
        st.iframe(race_page(records), height="content")
    st.caption(
        "A replay of real attempts from 26 December 2026, 8 times faster than real time. Each "
        "model tried each task once and did not see the tests. No model is called while you play."
    )

    st.markdown("#### What would this cost in a month?")
    per_day = st.slider("Similar tasks per day", 5, 200, 50, step=5, key="per_day")
    costs = monthly_costs(per_day)
    start_small, sonnet = (
        costs.set_index("Plan").loc[p, "Cost per month"]
        for p in ("Haiku first, then Sonnet", "Always Sonnet 5.6")
    )
    st.dataframe(
        costs, hide_index=True, width="stretch",
        column_config={"Cost per month": st.column_config.NumberColumn(format="$%.0f")},
    )
    st.info(
        f"**Start small and move up only when the tests fail.** On these five tasks, this solved "
        f"as many as always using Sonnet, for {1 - start_small / sonnet:.0%} less money. "
        "It is slower when a second try is needed.",
        icon=":material/lightbulb:",
    )
    st.caption(
        f"Assumes {WORK_DAYS} working days and that your tasks cost as much as these five. The "
        "last plan is calculated from the same attempts, and it needs good tests. Five tasks are a "
        "small sample. Costs are Claude Code's own estimates."
    )


def show_findings() -> None:
    """The three results, readable without any background."""
    import streamlit as st

    summary = pd.read_csv(RESULTS_DIR / "live" / "live_summary.csv").set_index("model")
    lat = pd.read_csv(RESULTS_DIR / "live" / "live_switch_latency.csv")
    slower = lat[(lat["model"] == "14B") & (lat["context_tokens"] == 4000)]["times_slower"].iloc[0]
    policies = load_policies().set_index("Approach")["Tasks passed (%)"]
    small, large = summary.loc["3B", "exact_call_%"], summary.loc["14B", "exact_call_%"]

    st.markdown("#### What I found")
    one, two, three = st.columns(3)
    with one.container(border=True, height="stretch"):
        st.metric("The small model is weaker", f"{small:.0f}% vs {large:.0f}%")
        st.write("How often the small (3B) and the large (14B) Qwen2.5 model chose exactly the "
            "expected action.")
    with two.container(border=True, height="stretch"):
        st.metric("Switching models is slow", f"{slower:.0f}x slower")
        st.write("The first step after a switch, in a conversation of about 3,000 words.")
    with three.container(border=True, height="stretch"):
        st.metric(
            "I improved my router",
            f"{policies[POLICY_NAMES['lgbm']]:.0f}% → "
            f"{policies[POLICY_NAMES['lgbm_careful']]:.0f}%",
        )
        st.write(
            f"Tasks passed. A simple rule gets {policies[POLICY_NAMES['workload_only']]:.0f}%, "
            "so they are about equal."
        )


def show_step(steps: pd.DataFrame, request: str, example: Example | None = None) -> None:
    """One step: what the user asked, what was expected and what each model did."""
    import streamlit as st

    with st.chat_message("user", avatar=":material/person:"):
        st.caption("The user asked")
        st.text(request)
    with st.chat_message("assistant", avatar=":material/flag:"):
        st.caption("The expected next action")
        if example:
            st.write(example.expected)
        else:
            st.code(format_reference(steps["ref"].iloc[0]), language="json", wrap_lines=True)

    for col, model in zip(st.columns(3), MODELS, strict=True):
        row = steps.loc[model]
        with col.container(border=True, height="stretch"):
            st.markdown(f"**{LABELS[model]}**")
            text = verdict(row["right_tool"], row["exact_call"])
            if row["exact_call"]:
                st.success(text, icon=":material/check_circle:")
            else:
                st.warning(text, icon=":material/error:")
            if example:
                st.write(example.summaries[model])
            with st.expander("Exact answer", expanded=example is None):
                st.code(row["reply"], language=None, wrap_lines=True)
                st.caption(f"Took {row['seconds']:.0f} s on a free GPU")


def show_examples() -> None:
    """Hand-picked examples, then every recorded step."""
    import streamlit as st

    steps, requests = load_live_steps(), load_requests()
    st.markdown("#### Same request, three models. Who gets it right?")
    titles = [e.title for e in EXAMPLES]
    chosen = st.segmented_control(
        "Pick an example", titles, default=titles[0], required=True, key="example"
    )
    example = EXAMPLES[titles.index(chosen)]
    here = steps[(steps["task"] == example.task) & (steps["step"] == example.step)]
    show_step(here.set_index("model"), requests[example.task, example.step], example)
    st.info(example.takeaway, icon=":material/lightbulb:")

    count = len(requests)
    if st.toggle(f"Browse all {count} recorded steps", key="browse"):
        keys = sorted(requests)
        task, step = st.selectbox(
            "Request", keys, format_func=lambda k: f"{requests[k][:110]} ({k[0]}, step {k[1]})"
        )
        here = steps[(steps["task"] == task) & (steps["step"] == step)]
        show_step(here.set_index("model"), requests[task, step])
    st.caption(
        "Each answer is compared with one recorded reference. A different action can still be "
        "reasonable, so this is not the same as success. "
        "Requests: BFCL, via TwinRouterBench (Apache 2.0). Names and accounts are fictional."
    )


def show_playground() -> None:
    """Tab 2: the visitor writes a request and sees the router's saved decision."""
    import streamlit as st

    st.markdown("#### Which model would my router pick?")
    assistant = st.segmented_control(
        "Who gets the request?", list(ASSISTANTS), default="tools", required=True,
        format_func=ASSISTANTS.get, key="assistant",
    )
    seen = pd.read_csv(RESULTS_DIR / "playground.csv").query("assistant == @assistant")
    stages = [s for s in STAGES if s in set(seen["stage"])]
    stage = st.segmented_control(
        "How far along is the job?", stages, default=stages[0], required=True,
        format_func=STAGES.get, key=f"stage_{assistant}",
    )
    text = st.text_area(
        "Your request", STARTER_TEXT[assistant], max_chars=600, key=f"text_{assistant}",
        help="Nothing you type is stored or sent to an AI model.",
    )
    row = route(text, assistant, stage)
    name, reason = ROUTES[row["tier"]]
    with st.container(border=True):
        st.metric("The router picks", name)
        st.write(reason)
        st.caption(
            f"Chance that the small model is enough: {row['small_is_enough_%']:.0f}%. "
            f"The router wants at least {row['confidence_needed_%']:.0f}%."
        )
    st.markdown("**What the router looked at**")
    one, two, three = st.columns(3)
    one.metric("Conversation length", f"{row['characters']:,}", help="In characters")
    two.metric("Task words", f"{row['reasoning_depth']:.0f}",
               help="Words such as fix, test, error, code and explain")
    three.metric("Tools used so far", f"{row['tool_call_count']:.0f}")
    st.info(
        "**The router does not understand your request.** It only reads simple clues like these. "
        "The kind of assistant matters far more than your words, which is why a simple rule does "
        "about as well.", icon=":material/lightbulb:",
    )
    st.caption(
        "Your text is added to a typical benchmark conversation of that kind (median values). "
        f"Your message added {row['extra_words']:.0f} task words. Decisions were calculated in "
        "advance by the improved router, trained on all 970 steps."
    )


def show_switching() -> None:
    """Measured time to read the conversation again after a model switch."""
    import streamlit as st

    st.markdown("#### Why not just switch to a cheaper model whenever a step looks easy?")
    st.write(
        "Because the new model has not read the conversation yet. It is like handing a long email "
        "thread to a new colleague: they must read all of it before they can reply."
    )
    lat = pd.read_csv(RESULTS_DIR / "live" / "live_switch_latency.csv")
    context = st.select_slider(
        "How long is the conversation?", sorted(lat["context_tokens"].unique()), value=4000,
        format_func=lambda n: f"about {n * 3 // 4:,} words",
    )
    model = st.segmented_control(
        "Which model takes over?", MODELS, default="14B", required=True,
        format_func=LABELS.get,
    )
    row = lat[(lat["context_tokens"] == context) & (lat["model"] == model)].iloc[0]
    st.metric("After a switch, the next step is", f"{row['times_slower']:.0f}x slower")
    bars = pd.DataFrame({
        "Situation": ["Same model", "New model"],
        "Seconds to read": [row["warm_s"], row["cold_s"]],
    })
    st.bar_chart(
        bars, x="Situation", y="Seconds to read", horizontal=True, height=190, sort=False,
        x_label="", y_label="Seconds to read the conversation", color="#2a78d6",
    )
    st.write(
        f"**{row['warm_s']:.1f} seconds** if the same model continues, "
        f"**{row['cold_s']:.0f} seconds** if a new one takes over."
    )
    st.caption(
        "Measured on free Kaggle GPUs, which are slow. Faster hardware shrinks the seconds, so "
        "the ratio matters more. Word counts are estimates (4 tokens to 3 words)."
    )


def show_router() -> None:
    """The routers against simple baselines on the labelled benchmark."""
    import streamlit as st

    st.markdown("#### Did my router choose well?")
    coding = load_policies(subset="swebench").set_index("Approach")["Tasks passed (%)"]
    df = load_policies()
    by_name = df.set_index("Approach")
    rule, first, improved = (
        by_name.loc[POLICY_NAMES[p]] for p in ("workload_only", "lgbm", "lgbm_careful")
    )
    st.markdown(
        f"""
- **Problem:** my first router passed {first.iloc[0]:.0f}% of tasks, but only
  {coding[POLICY_NAMES["lgbm"]]:.0f}% of coding tasks. One step sent to a weak model fails the
  whole task.
- **Fix:** when the router is unsure, it now picks a stronger model.
- **Result:** it passes **{improved.iloc[0]:.0f}%** overall and
  {coding[POLICY_NAMES["lgbm_careful"]]:.0f}% of coding tasks. It saves
  {improved.iloc[1]:.0f}% of the cost, down from {first.iloc[1]:.0f}%.

A simple rule that sends each task type to one fixed model passes **{rule.iloc[0]:.0f}%** and
saves {rule.iloc[1]:.0f}%. The difference is within the margin of error, so I call it a tie.
"""
    )
    percent = {"min_value": 0, "max_value": 100, "format": "%.0f%%"}
    st.dataframe(
        df, hide_index=True, width="stretch",
        column_config={
            name: st.column_config.ProgressColumn(name, width="small", **percent)
            for name in df.columns[1:]
        },
    )
    st.write(
        "**Why?** In this benchmark, almost all hard steps are coding steps. Recognising a coding "
        "task is most of the work, so a complex router has little left to add."
    )
    st.caption(
        "*Perfect choices* means always picking the cheapest model that works, which no real "
        "router can know in advance. "
        "970 labelled steps from TwinRouterBench, 5-fold cross-validation grouped by task, "
        "repeated with five random splits. The rule is told the task type; my router is not. "
        "Savings are estimates from the benchmark's prices, compared with always using "
        "the strongest model."
    )


def show_about() -> None:
    """Method, vocabulary and limits."""
    import streamlit as st

    st.markdown(
        f"""
#### How I tested it
1. **Trained a router** to predict, for each step, the cheapest model that is good enough.
2. **Compared it with simple rules** on 970 labelled steps it had not seen in training.
3. **Ran three real models** (Qwen2.5-3B, 7B and 14B-Instruct) on the same recorded
   steps, on free Kaggle GPUs.
4. **Timed a model switch** at five conversation lengths.
5. **Gave five coding tasks to three Claude models** and checked them with tests they had not
   seen. This is the race.

#### Words used here
- **AI agent:** a program that lets an AI model use tools, such as booking or file tools, one step
  at a time.
- **Router:** the part that decides which model handles the next step.
- **3B, 7B, 14B:** model size in billions of parameters. Larger models are usually better, but
  slower and more expensive.

#### Limits
- Answers were compared with one reference each, which is not the same as task success.
- The real runs cover tool use only. Ten very long steps were skipped.
- The race has five tasks from one project and one attempt per model.
- The gap between the medium and the large model is within the margin of error.

Everything here is replayed from saved results. [Code, data and full method on GitHub]({REPO_URL})
"""
    )


def show_results() -> None:
    """Tab 3: the findings, with one topic open at a time."""
    import streamlit as st

    show_findings()
    section = st.segmented_control(
        "Look closer", SECTIONS, default=SECTIONS[0], required=True, key="section"
    )
    topics = [show_examples, show_switching, show_router, show_about]
    topics[SECTIONS.index(section)]()


def run_app() -> None:
    """Main Streamlit application."""
    import streamlit as st

    st.set_page_config(
        page_title="Agent Step Router", page_icon=":material/alt_route:", layout="centered"
    )
    st.title("Agent Step Router")
    st.markdown(
        "Big AI models are better, but they cost more. **When is a small, cheap model good "
        f"enough?** Guess first, then see what really happened. [View the code]({REPO_URL})"
    )
    race, playground, results = st.tabs(["The race", "Try my router", "What I found"])
    with race:
        show_race()
    with playground:
        show_playground()
    with results:
        show_results()


if __name__ == "__main__":
    run_app()
