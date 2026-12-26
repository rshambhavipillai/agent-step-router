"""Give the same coding task to several models and check each result with real tests.

Every attempt starts from a fresh copy of the project in a temporary folder. The model
runs in Claude Code's restricted mode, so it can edit files in that copy but cannot run
commands. Test files and test settings are put back before the tests run, so a model
cannot pass by changing the tests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from switchcheck.judge import Prices
from switchcheck.results import (
    OTHER,
    TASK_TYPES,
    Run,
    git_root,
    guess_type,
    results_file,
    save_run,
)

MAX_ATTEMPTS = 12
MAX_TURNS = 40
TOOLS = "Read,Edit,Write,Glob,Grep"
MODEL_TIMEOUT = 20 * 60
TEST_FILE = re.compile(
    r"(^|/)(tests?|__tests__|spec)/|(^|/)(test_[^/]*|conftest\.py|pytest\.(ini|toml)|tox\.ini)$"
    r"|(_test|\.test|\.spec)\.[^/]+$"
    r"|(^|/)(pyproject\.toml|setup\.cfg|package\.json|Makefile|noxfile\.py)$"
    r"|(^|/)((jest|vitest|playwright)\.config\.[^/]+|(site|user)customize\.py)$"
)
SECRET_FILE = re.compile(
    r"(^|/)(\.env(rc)?|\.env\.(?!(example|sample|template)$)[^/]+|\.netrc|\.npmrc|\.pypirc"
    r"|id_(rsa|dsa|ecdsa|ed25519)|[^/]*credentials(\.json)?|secrets\.[^/]+"
    r"|[^/]*service[-_]?account[^/]*\.json|[^/]+\.(pem|key|p12|pfx))$",
    re.IGNORECASE,
)
# Git settings in variables can hold passwords, and Git fails if only some are removed.
SECRET_VARIABLE = re.compile(
    r"KEY|TOKEN|SECRET|PASS|CREDENTIAL|DATABASE_URL|_DSN$|^GIT_CONFIG_(COUNT|VALUE)", re.IGNORECASE
)
EXAMPLE_TASK = "Fix split_bill so that the shares always add up to the total"
EXAMPLE_FILES = {
    "bill.py": '''def split_bill(total_cents: int, people: int) -> list[int]:
    """Split a bill into whole cents. The first people pay any extra cents."""
    return [round(total_cents / people)] * people
''',
    "test_bill.py": '''import unittest

from bill import split_bill


class TestBill(unittest.TestCase):
    def test_shares_add_up(self):
        self.assertEqual(split_bill(1000, 3), [334, 333, 333])
        self.assertEqual(split_bill(5, 4), [2, 1, 1, 1])

    def test_even_split(self):
        self.assertEqual(split_bill(900, 3), [300, 300, 300])
''',
}
INSTRUCTIONS = (
    "Complete the task below by editing the files in this folder. You cannot run commands. "
    "Do not change the tests. They will be run after you finish.\n\nTask: "
)


class CompareError(Exception):
    """A problem with the setup. It says nothing about how good a model is."""


@dataclass(frozen=True)
class Answer:
    """What Claude Code reported about one attempt."""

    model: str
    cost: float
    hit_limit: bool
    tokens: int = 0


def run_command(command: str | list[str], folder: Path, timeout: float, text: str = "",
                env: dict[str, str] | None = None) -> tuple[int | None, str]:
    """Run a command and return (exit code, output). The code is None after a timeout.

    Output goes to a file, and the whole process group is stopped on a timeout, so a
    leftover child process cannot keep us waiting.
    """
    windows = os.name == "nt"
    group = {} if windows else {"start_new_session": True}
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as feed:
        feed.write(text.encode("utf-8"))
        feed.seek(0)
        # A text command is the user's own --test value, so it needs a shell. Nothing written
        # by a model ever becomes part of a command.
        process = subprocess.Popen(  # nosemgrep
            command, cwd=folder, shell=isinstance(command, str), stdin=feed, stdout=out,
            stderr=subprocess.STDOUT, env=env, **group,
        )
        try:
            code: int | None = process.wait(timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as stop:
            if windows:
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)],
                               capture_output=True, check=False)
            else:
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            if isinstance(stop, KeyboardInterrupt):
                raise
            code = None
        out.seek(0)
        return code, out.read().decode("utf-8", errors="replace")


def _git_list(root: Path, *options: str) -> set[str]:
    done = subprocess.run(["git", "ls-files", "-z", *options], cwd=root, capture_output=True,
                          check=False)
    if done.returncode:
        raise CompareError("Run this inside a Git project.")
    return {n for n in done.stdout.decode("utf-8", errors="replace").split("\0") if n}


def project_files(root: Path) -> tuple[list[str], list[str]]:
    """Return (files to copy, files left out for safety).

    Ignored files stay out, even if Git tracked them before they were ignored. So do
    links, which can point outside the project, and files that usually hold secrets.
    """
    if any(entry.startswith("160000 ") for entry in _git_list(root, "--stage")):
        raise CompareError("Projects with Git submodules are not supported yet.")
    names = _git_list(root, "--cached", "--others", "--exclude-standard")
    unsafe = _git_list(root, "--cached", "--ignored", "--exclude-standard")
    inside = root.resolve()
    for name in names:
        path = root / name
        linked = path.is_symlink() or path.resolve() != inside / name
        if linked or SECRET_FILE.search(name):
            unsafe.add(name)
    return sorted(n for n in names - unsafe if (root / n).is_file()), sorted(unsafe)


def copy_files(root: Path, files: list[str], target: Path) -> None:
    for name in files:
        (target / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(root / name, target / name)
        (target / name).chmod((target / name).stat().st_mode | stat.S_IWUSR)


def restore_tests(snapshot: Path, files: list[str], copy: Path) -> None:
    """Undo every change the model made to test files."""
    for path in list(copy.rglob("*")):
        name = path.relative_to(copy).as_posix()
        if path.is_file() and TEST_FILE.search(name) and name not in files:
            path.unlink()
    copy_files(snapshot, [f for f in files if TEST_FILE.search(f)], copy)


def run_tests(command: str, copy: Path, inside: Path, timeout: float) -> tuple[bool | None, str]:
    """Run the tests on the copy, from the same subfolder the user is in.

    Python imports the copy's code. Variables that look like secrets are not passed on,
    because the tests run code written by a model. The result is None after a timeout.
    """
    paths = [str(copy), str(copy / "src"), str(copy / inside), os.environ.get("PYTHONPATH", "")]
    safe = {k: v for k, v in os.environ.items() if not SECRET_VARIABLE.search(k)}
    env = {**safe, "PYTHONPATH": os.pathsep.join(p for p in paths if p),
           "PYTHONDONTWRITEBYTECODE": "1"}
    code, output = run_command(command, copy / inside, timeout, env=env)
    return None if code is None else code == 0, output


def ask_claude(task: str, model: str, folder: Path, max_cost: float) -> Answer:
    """Let one model work on the copy, and return its real name and cost."""
    program = shutil.which("claude")
    if not program:
        raise CompareError("Claude Code was not found. Check that `claude` works here.")
    command = [
        program, "-p", "--restricted", "--safe-mode", "--strict-mcp-config",
        "--disable-slash-commands", "--disallowedTools", "mcp__*", "--tools", TOOLS,
        "--model", model,
        "--permission-mode", "acceptEdits",
        "--permission-prompts", "none", "--output-format", "json", "--no-session-persistence",
        "--max-turns", str(MAX_TURNS), "--max-budget-usd", f"{max_cost:g}",
    ]
    env = {k: v for k, v in os.environ.items() if k != "CLAUDECODE"}
    env["ENABLE_CLAUDEAI_MCP_SERVERS"] = "false"  # connected apps, such as email
    code, output = run_command(command, folder, MODEL_TIMEOUT, INSTRUCTIONS + task, env)
    if code is None:
        raise CompareError(f"{model} did not finish within {MODEL_TIMEOUT // 60} minutes.")
    result = _last_result(output)
    if result is None:
        hint = " Try `claude update`." if "unknown option" in output else ""
        raise CompareError(f"Claude Code gave no result.{hint}\n{output.strip()[-500:]}")
    hit_limit = result.get("subtype") in ("error_max_budget_usd", "error_max_turns")
    if result.get("is_error") and not hit_limit:
        reason = result.get("result") or result.get("subtype")
        raise CompareError(f"Claude Code stopped: {reason}")
    usage = result.get("modelUsage") or {}
    main = max(usage, key=lambda m: usage[m].get("costUSD") or 0) if usage else model
    tokens = sum(
        used.get(kind) or 0 for used in usage.values()
        for kind in ("inputTokens", "cacheReadInputTokens", "cacheCreationInputTokens")
    )
    return Answer(main, float(result.get("total_cost_usd") or 0), hit_limit, tokens)


def _last_result(output: str) -> dict | None:
    for line in reversed(output.splitlines()):
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict) and record.get("type") == "result":
            return record
    return None


def compare(root: Path, inside: Path, task: str, test: str, models: Sequence[str], runs: int,
            max_cost: float, test_timeout: float, task_type: str, prices: Prices,
            confirm: Callable[[], bool], save: bool = True) -> list[Run]:
    """Run every attempt and save each result as soon as it is known."""
    files, left_out = project_files(root)
    if left_out:
        shown = ", ".join(left_out[:5]) + (", ..." if len(left_out) > 5 else "")
        print(f"Left out for safety: {shown}")
    # Two folders with the same name are still two projects.
    project = f"{root.name}-{hashlib.sha256(str(root.resolve()).encode()).hexdigest()[:8]}"
    results: list[Run] = []
    with tempfile.TemporaryDirectory(prefix="switchcheck-", ignore_cleanup_errors=True) as temp:
        snapshot, before = Path(temp) / "snapshot", Path(temp) / "before"
        copy_files(root, files, snapshot)
        copy_files(snapshot, files, before)
        (before / inside).mkdir(parents=True, exist_ok=True)
        print(f"Running your tests on a clean copy: {test}")
        passed, output = run_tests(test, before, inside, test_timeout)
        if passed is None:
            raise CompareError(
                f"Your tests did not finish within {test_timeout:.0f} seconds. "
                "Choose a faster test command or raise --test-timeout."
            )
        if passed:
            raise CompareError(
                "The tests already pass, so they cannot show which model solves the task.\n"
                "Add a test that fails now and should pass when the task is done."
            )
        print("They fail before the change, as they should. End of the test output:\n")
        print("\n".join(f"    {line}" for line in output.strip().splitlines()[-6:]))
        print("\nIf that looks like a setup problem and not your task, answer no.")
        if not confirm():
            return []

        for number in range(1, runs + 1):
            for model in models:
                copy = Path(tempfile.mkdtemp(prefix="attempt-", dir=temp))
                copy_files(snapshot, files, copy)
                print(f"  {model}, run {number}: working...", flush=True)
                started = time.monotonic()
                try:
                    answer = ask_claude(task, model, copy, max_cost)
                except CompareError as problem:
                    print(f"\nStopped, and this attempt is not counted. {problem}")
                    return results
                seconds = time.monotonic() - started
                restore_tests(snapshot, files, copy)
                (copy / inside).mkdir(parents=True, exist_ok=True)
                passed, _ = run_tests(test, copy, inside, test_timeout)
                run = Run(
                    time=datetime.now(UTC).isoformat(timespec="seconds"),
                    project=project, task=task, task_type=task_type, model=answer.model,
                    passed=bool(passed), cost=round(answer.cost, 4), seconds=round(seconds, 1),
                )
                if save:
                    save_run(run)
                results.append(run)
                note = " (reached the limit)" if answer.hit_limit else ""
                if passed is None:  # they finished before the change, so the change is at fault
                    note += " (tests never finished)"
                print(f"  {prices.name(run.model)}, run {number}: "
                      f"{'passed' if passed else 'failed'}{note}, ${run.cost:.2f}, "
                      f"{seconds:.0f} s, {answer.tokens:,} tokens read")
    return results


def report(results: list[Run], prices: Prices) -> str:
    """Table with the pass count and the cost per solved task."""
    from switchcheck.cli import money, table

    rows = [("Model", "Tests passed", "Average cost", "Cost per solved task")]
    for model in dict.fromkeys(r.model for r in results):
        own = [r for r in results if r.model == model]
        solved, spent = sum(r.passed for r in own), sum(r.cost for r in own)
        runs = "run" if len(own) == 1 else "runs"
        rows.append((prices.name(model), f"{solved} of {len(own)} {runs}",
                     money(spent / len(own)), money(spent / solved) if solved else "not solved"))
    return "\n\n".join([
        table(rows),
        "One task and a few runs are only a hint: a model can pass or fail by luck.\n"
        "Costs are Claude Code's own estimates. The models could edit files, but not run\n"
        "commands, which is harder than normal Claude Code use.",
    ])


def _project_root() -> Path:
    root = git_root()
    if root is None:
        raise CompareError("Run this inside a Git project.")
    return root


def _practice_project(root: Path) -> Path:
    for name, text in EXAMPLE_FILES.items():
        (root / name).write_text(text, encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=root, check=True, capture_output=True)
    return root


def main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="switchcheck compare",
        description="Give the same task to several models and check the results with your tests. "
        "This uses your Claude Code allowance.",
    )
    parser.add_argument("task", nargs="?", help='what to do, for example "Fix the date bug"')
    parser.add_argument("--example", action="store_true", help="use a small practice task")
    parser.add_argument("--test", help='test command, for example "pytest -q"')
    parser.add_argument("--models", default="sonnet,haiku", help="default: sonnet,haiku")
    parser.add_argument("--runs", type=int, default=1, help="attempts per model (default: 1)")
    parser.add_argument("--max-cost", type=float, default=0.5,
                        help="stop an attempt near this many USD (default: 0.50)")
    parser.add_argument("--test-timeout", type=float, default=300, help="seconds (default: 300)")
    parser.add_argument("--type", choices=[*TASK_TYPES, OTHER], help="type of task")
    parser.add_argument("--yes", action="store_true", help="do not ask before starting")
    args = parser.parse_args(argv)

    models = list(dict.fromkeys(m.strip() for m in args.models.split(",") if m.strip()))
    attempts = len(models) * args.runs
    if args.example:
        args.task, args.test = EXAMPLE_TASK, f'"{sys.executable}" -m unittest -q'
    elif not args.task or not args.test:
        parser.error("give a task and --test, or use --example")
    if not args.task.strip() or args.runs < 1 or args.max_cost <= 0 or not models:
        parser.error("give a task, at least one model and run, and a cost limit above 0")
    if attempts > MAX_ATTEMPTS:
        parser.error(f"{attempts} attempts is over the safety limit of {MAX_ATTEMPTS}")
    task_type = args.type or guess_type(args.task)

    def confirm() -> bool:
        print(f"\nTask type: {task_type}. Plan: {attempts} attempts ({', '.join(models)}), each "
              f"stopped near ${args.max_cost:.2f}.\nThat is at most about "
              f"${attempts * args.max_cost:.2f} of Claude Code usage.")
        if os.environ.get("ANTHROPIC_API_KEY"):
            print("Warning: ANTHROPIC_API_KEY is set, so this can be billed to your API account.")
        print("Your tests will then run code written by the models on this computer.")
        if args.yes:
            return True
        try:
            return input("Start? [y/N] ").strip().lower() in ("y", "yes")
        except EOFError:
            return False

    prices = Prices()
    practice = tempfile.TemporaryDirectory(prefix="switchcheck-", ignore_cleanup_errors=True)
    try:
        root = _practice_project(Path(practice.name)) if args.example else _project_root()
        inside = Path() if args.example else Path.cwd().resolve().relative_to(root.resolve())
        results = compare(root, inside, args.task, args.test, models, args.runs, args.max_cost,
                          args.test_timeout, task_type, prices, confirm, not args.example)
    except CompareError as problem:
        print(problem, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStopped. Finished attempts are saved.", file=sys.stderr)
        return 130
    finally:
        practice.cleanup()
    if not results:
        print("No attempt was finished.")
        return 1
    print("\n" + report(results, prices))
    print("\nPractice results are not saved." if args.example else
          f"\nSaved in {results_file()} for `switchcheck suggest`.")
    return 0
