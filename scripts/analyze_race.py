"""Summarise the five harder coding tasks solved by three Claude models.

The raw results come from `switchcheck compare` (one attempt per model and task). The
models did not see the tests that checked their work.

Usage: python scripts/analyze_race.py
Writes results/race/race_summary.csv.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

RACE_DIR = Path("results/race")
NAMES = {"haiku": "Haiku 5.5", "sonnet": "Sonnet 5.6", "opus": "Opus 5.6"}
FALLBACK = "Haiku first, then Sonnet"


def summarise(records: list[dict]) -> pd.DataFrame:
    """Solved tasks, cost and time for each model, and for starting small.

    "Haiku first, then Sonnet" pays for Haiku on every task, and for Sonnet only on the
    tasks where Haiku's tests failed. It is calculated from the same attempts.
    """
    df = pd.DataFrame(records)
    passed, cost, seconds = (
        df.pivot(index="name", columns="alias", values=v) for v in ("passed", "cost", "seconds")
    )
    passed = passed.astype(bool)
    rows = [
        {"strategy": f"Always {NAMES[m]}", "solved": passed[m].sum(), "cost_usd": cost[m].sum(),
         "seconds": seconds[m].sum()}
        for m in ("opus", "sonnet", "haiku")
    ]
    retry = ~passed["haiku"]
    rows.append({
        "strategy": FALLBACK, "solved": (passed["haiku"] | passed["sonnet"]).sum(),
        "cost_usd": cost["haiku"].sum() + cost["sonnet"][retry].sum(),
        "seconds": seconds["haiku"].sum() + seconds["sonnet"][retry].sum(),
    })
    table = pd.DataFrame(rows)
    table["tasks"] = len(passed)
    table["cost_per_solved_usd"] = table["cost_usd"] / table["solved"]
    return table.round(4)


def readme_section() -> list[str]:
    """README lines for the coding tasks, read from the saved summary."""
    table = pd.read_csv(RACE_DIR / "race_summary.csv")
    lines = [
        "### Three Claude models on five harder coding tasks",
        "",
        "Real improvements to `switchcheck`, one attempt per model and task. The models saw a full",
        "description, but not the tests.",
        "",
        "| Strategy | Tasks solved | Total cost | Cost per solved task | Total time |",
        "|---|---|---|---|---|",
    ]
    lines += [
        f"| {r.strategy} | {r.solved} of {r.tasks} | ${r.cost_usd:.2f} "
        f"| ${r.cost_per_solved_usd:.2f} | {r.seconds:.0f} s |"
        for r in table.itertuples()
    ]
    return [
        *lines,
        "",
        "The last row is calculated from the same attempts: Sonnet is paid for only where the",
        "tests failed for Haiku. That needs good tests, and a second try takes extra time.",
        "Five tasks from one project and one attempt each are a small sample, so this shows the",
        "idea and does not rank the models. Costs are Claude Code's own estimates.",
        "",
    ]


def main() -> None:
    records = json.loads((RACE_DIR / "harder_results.json").read_text(encoding="utf-8"))
    table = summarise(records)
    table.to_csv(RACE_DIR / "race_summary.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
