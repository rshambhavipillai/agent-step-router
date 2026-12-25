"""Suggest a model for a task from the user's own compare results.

With enough results, it picks the model with the lowest cost per solved task among those
that usually pass. Without them it falls back to a general starting rule and says so.
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from switchcheck.judge import Prices
from switchcheck.logs import find_sessions, projects_dir, read_session
from switchcheck.results import OTHER, TASK_TYPES, Run, git_root, guess_type, load_runs

MIN_TASKS = 5
GOOD_TASKS = 15
MIN_PASS_RATE = 0.8
# A guess, not a measured result. Doubtful types get the stronger model.
STARTING_RULE = {"question": "Haiku", "docs": "Sonnet", "tests": "Sonnet"}
STRONG = "Opus"


@dataclass(frozen=True)
class Record:
    """How one model did on one type of task. Every task counts once."""

    model: str
    tasks: int
    pass_rate: float
    cost_per_solved: float | None


def records(runs: list[Run], task_type: str) -> list[Record]:
    """Summarise results per model, averaging repeated runs of a task first."""
    grouped: dict[str, dict[tuple[str, str], list[Run]]] = {}
    for run in runs:
        if run.task_type == task_type:
            tasks = grouped.setdefault(run.model, {})
            tasks.setdefault((run.project, run.task), []).append(run)
    found = []
    for model, tasks in grouped.items():
        rates = [sum(r.passed for r in t) / len(t) for t in tasks.values()]
        costs = [sum(r.cost for r in t) / len(t) for t in tasks.values()]
        solved = sum(rates)
        found.append(Record(model, len(tasks), solved / len(tasks),
                            sum(costs) / solved if solved else None))
    return sorted(found, key=lambda r: r.model)


def choose(found: list[Record]) -> Record | None:
    """Lowest cost per solved task among models with enough good results."""
    good = [r for r in found if r.tasks >= MIN_TASKS and r.pass_rate >= MIN_PASS_RATE]
    return min(good, key=lambda r: r.cost_per_solved or 0, default=None)


def switching_note(prices: Prices, folders: list[Path], target: str | None, family: str,
                   now: datetime) -> str | None:
    """Warn if a recent conversation in these folders would have to be read again."""
    names = {re.sub(r"[^A-Za-z0-9]", "-", str(f)).lower() for f in folders}
    paths = [p for p in find_sessions(projects_dir()) if p.parent.name.lower() in names]
    if not paths:
        return None
    steps = read_session(paths[0]).steps
    if not steps or steps[-1].time is None or steps[-1].model == target:
        return None
    last = steps[-1]
    if target is None and prices.name(last.model).startswith(family):
        return None
    long_cache = any(s.write_1h for s in steps)
    if now - last.time > (timedelta(hours=1) if long_cache else timedelta(minutes=5)):
        return None
    note = (f"Your latest session here uses {prices.name(last.model)} and holds about "
            f"{last.prompt:,} tokens.\nAnother model would have to read them again")
    price = prices.find(target) if target else None
    if price:
        if price.get("long_prompt") and last.prompt > price["long_prompt"]["over_tokens"]:
            price = price["long_prompt"]
        write = price["write_1h" if long_cache else "write_5m"]
        note += f", which costs about ${last.prompt * write / 1e6:.2f}"
    return note + ".\nFor a separate task, start a new session instead."


def advice(task: str, task_type: str, guessed: bool, runs: list[Run], prices: Prices,
           folders: list[Path], now: datetime) -> str:
    """The full suggestion with its evidence."""
    from switchcheck.cli import money, table

    found = records(runs, task_type)
    best = choose(found)
    source = "guessed from your words, change it with --type" if guessed else "chosen by you"
    lines = [f"Task type:   {task_type} ({source})"]
    if best:
        level = "medium" if best.tasks < GOOD_TASKS else "good"
        lines += [
            f"Suggestion:  {prices.name(best.model)}",
            f"Why:         lowest cost per solved task among models that passed at least "
            f"{MIN_PASS_RATE:.0%}",
            f"Evidence:    {level} ({best.tasks} of your own tasks)",
        ]
    else:
        lines += [
            f"Suggestion:  {STARTING_RULE.get(task_type, STRONG)}",
            "Why:         a general starting rule, not tested on your work",
            "Evidence:    none yet",
        ]
    parts = ["\n".join(lines)]
    if found:
        rows = [("Your results", "Tasks", "Passed", "Cost per solved task")]
        rows += [(prices.name(r.model), str(r.tasks), f"{r.pass_rate:.0%}",
                  money(r.cost_per_solved) if r.cost_per_solved is not None else "not solved")
                 for r in found]
        parts.append(table(rows))
    if not best:
        if task_type == "question":
            parts.append("`compare` cannot test questions, because there are no tests to run.")
        else:
            parts.append(f"A suggestion from your results needs {MIN_TASKS} different "
                         f"{task_type} tasks\nand a model that passes {MIN_PASS_RATE:.0%} of them. "
                         "Add some with `switchcheck compare`.")
    family = STARTING_RULE.get(task_type, STRONG)
    note = switching_note(prices, folders, best.model if best else None, family, now)
    if note:
        parts.append(note)
    parts.append("This reads the type of task, not how hard it is. Use a stronger model if it "
                 "gets stuck.")
    return "\n\n".join(parts)


def main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="switchcheck suggest",
        description="Suggest a model for a task from your own compare results. Calls no model.",
    )
    parser.add_argument("task", help='for example "Fix the date bug in the login page"')
    parser.add_argument("--type", choices=[*TASK_TYPES, OTHER], help="type of task")
    args = parser.parse_args(argv)
    folders = [f for f in (Path.cwd(), git_root()) if f]
    print(advice(args.task, args.type or guess_type(args.task), args.type is None, load_runs(),
                 Prices(), folders, datetime.now(UTC)))
    return 0
