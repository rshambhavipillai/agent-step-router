"""Command line: check past switches, or run `compare` and `suggest`."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from switchcheck import compare, suggest
from switchcheck.judge import Prices, Switch, judge, whole_session_cost
from switchcheck.logs import Session, Step, find_sessions, projects_dir, read_session

EXAMPLE = Path(__file__).with_name("example.jsonl")
UNKNOWN = "price unknown"
WHY_LOST = {
    "expired": "after a long break the saved conversation had expired",
    "shortened": "the conversation had been shortened",
}


def money(value: float | None) -> str:
    if value is None:
        return UNKNOWN
    return f"${value:.2f}" if value == 0 or value >= 0.01 else "under $0.01"


def verdict(switch: Switch) -> str:
    """Say in plain words what the switch did to the bill."""
    if switch.saved is None:
        return UNKNOWN
    if abs(switch.saved) < 0.005:
        return "about even"
    if switch.saved > 0:
        return f"saved {money(switch.saved)}"
    word = "wasted" if switch.cheaper_model else "extra cost"
    return f"{word} {money(-switch.saved)}"


def table(rows: list[Sequence[str]]) -> str:
    """Align columns with spaces; the first row is the header."""
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return "\n".join(
        "  ".join(c.ljust(w) for c, w in zip(r, widths, strict=True)).rstrip() for r in rows
    )


def session_report(session: Session, prices: Prices) -> str:
    """Full report for one session."""
    steps = session.steps
    by_model: dict[str, list] = {}
    for step in steps:
        by_model.setdefault(step.model, []).append(step)
    rows = [("Model", "Steps", "Cost")]
    for model, own in by_model.items():
        cost = sum(prices.cost(s) for s in own) if prices.find(model) else None
        rows.append((prices.name(model), str(len(own)), money(cost)))
    parts = [f"Session {session.path.stem}: {len(steps)} steps", table(rows)]

    switches = judge(steps, prices)
    if not switches:
        parts.append("No model switches in this session. Try: switchcheck --all")
    else:
        rows = [("Switch", "Models", "Steps", "Re-read tokens", "Result")]
        for n, s in enumerate(switches, start=1):
            path = f"{prices.name(s.old)} -> {prices.name(s.new)}"
            path += " -> back" if s.returned else ""
            span = str(s.first_step)
            span += f"-{s.last_step}" if s.last_step > s.first_step else ""
            rows.append((str(n), path, span, f"{s.reloaded_tokens:,}", verdict(s)))
        parts.append(table(rows))
        parts += [
            f"Switch {n}: {WHY_LOST[s.cache_lost]}, so any model\n"
            "had to read it again. The switch itself added no re-reading."
            for n, s in enumerate(switches, start=1) if s.cache_lost
        ]
        parts.append(summary(switches))
    parts.append(comparison(steps, prices))

    parts.append(
        "Estimates that assume every model uses the same number of tokens. Models from\n"
        "Opus 4.7 on can count the same text as about 30% more tokens than older ones.\n"
        f"Prices checked {prices.checked}. Logs can miss some output tokens.\n"
        "This checks cost only, not whether the answers were good enough."
    )
    if session.fast_steps:
        parts.append(f"{session.fast_steps} steps used fast mode, but are priced as standard.")
    return "\n\n".join(parts)


def comparison(steps: list[Step], prices: Prices) -> str:
    """The whole session priced on one model at a time."""
    actual = [prices.cost(s) for s in steps]
    known = None not in actual
    rows = [("Whole session on one model", "Cost")]
    rows.append(("What you used", money(sum(actual) if known else None)))
    main_model = Counter(s.model for s in steps).most_common(1)[0][0]
    for model in dict.fromkeys([main_model, *prices.compare]):
        rows.append((f"Only {prices.name(model)}", money(whole_session_cost(steps, model, prices))))
    return table(rows)


def summary(switches: list[Switch]) -> str:
    """One sentence about the moves to a cheaper model."""
    down = [s.saved for s in switches if s.cheaper_model and s.saved is not None]
    if not down:
        return "No move to a cheaper model to judge."
    total, good = sum(down), sum(v >= 0.005 for v in down)
    word = "saved" if total >= 0 else "wasted"
    return (
        f"Moving to a cheaper model {word} {money(abs(total))} in total "
        f"({good} of {len(down)} paid off)."
    )


def all_report(paths: list[Path], prices: Prices) -> str:
    """One line per session that contains a switch."""
    rows = [("Date", "Steps", "Switches", "Moves to a cheaper model", "Session")]
    for path in paths:
        session = read_session(path)
        switches = judge(session.steps, prices)
        if not switches:
            continue
        down = [s.saved for s in switches if s.cheaper_model and s.saved is not None]
        total = sum(down)
        if down:
            result = f"{'saved' if total >= 0 else 'wasted'} {money(abs(total))}"
        elif any(s.saved is None for s in switches):
            result = UNKNOWN
        else:
            result = "none"
        time = session.steps[0].time
        rows.append((
            time.date().isoformat() if time else "?", str(len(session.steps)),
            str(len(switches)), result, str(path),
        ))
    found = f"{len(paths)} sessions checked, {len(rows) - 1} with a model switch."
    if len(rows) == 1:
        return found
    return f"{found}\n\n{table(rows)}\n\nFor details: switchcheck \"<session path>\""


def main(argv: Sequence[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["compare"]:
        return compare.main(argv[1:])
    if argv[:1] == ["suggest"]:
        return suggest.main(argv[1:])
    parser = argparse.ArgumentParser(
        prog="switchcheck",
        description="Did switching models in Claude Code save or waste money? "
        "Reads logs on this computer and sends nothing.",
        epilog='More commands: switchcheck compare "task" --test "pytest" | '
        'switchcheck suggest "task"',
    )
    parser.add_argument("file", nargs="?", type=Path, help="session log (default: the newest)")
    parser.add_argument("--all", action="store_true", help="list every session with a switch")
    parser.add_argument("--example", action="store_true", help="use a made-up example session")
    parser.add_argument("--prices", type=Path, help="your own copy of prices.json")
    args = parser.parse_args(argv)

    prices = Prices(args.prices) if args.prices else Prices()
    if args.example:
        print("Example session with made-up token counts\n")
        print(session_report(read_session(EXAMPLE), prices))
        return 0
    if args.file:
        paths = [args.file]
        if not args.file.is_file():
            print(f"File not found: {args.file}", file=sys.stderr)
            return 1
    else:
        paths = find_sessions(projects_dir())
        if not paths:
            print(f"No Claude Code logs in {projects_dir()}. Try: switchcheck --example",
                  file=sys.stderr)
            return 1
    if args.all:
        print(all_report(paths, prices))
        return 0
    session = next((s for s in map(read_session, paths) if s.steps), None)
    if session is None:
        print("No model replies found in the logs.", file=sys.stderr)
        return 1
    print(session_report(session, prices))
    return 0


if __name__ == "__main__":
    sys.exit(main())
