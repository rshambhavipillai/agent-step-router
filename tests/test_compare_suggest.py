"""Tests for `switchcheck compare` and `switchcheck suggest`. No model is called."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from switchcheck import compare as compare_module
from switchcheck.cli import main
from switchcheck.compare import (
    Answer,
    CompareError,
    ask_claude,
    project_files,
    run_command,
    run_tests,
)
from switchcheck.judge import Prices
from switchcheck.results import Run, guess_type, load_runs, results_file, save_run
from switchcheck.suggest import advice, choose, records

OPUS, SONNET, HAIKU = "claude-opus-5-6", "claude-sonnet-5-6", "claude-haiku-5-5"
NOW = datetime(2026, 12, 25, tzinfo=UTC)
TEST = f'"{sys.executable}" -m pytest -q -p no:cacheprovider'


@pytest.fixture(autouse=True)
def _own_folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SWITCHCHECK_HOME", str(tmp_path / "saved"))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude"))


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "project"
    (root / "tests").mkdir(parents=True)
    (root / "calc.py").write_text("def add(a, b):\n    return a - b\n")
    (root / "tests" / "test_calc.py").write_text(
        "from calc import add\n\ndef test_add():\n    assert add(2, 3) == 5\n"
    )
    (root / ".gitignore").write_text(".env\n")
    (root / ".env").write_text("SECRET=1\n")
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    monkeypatch.chdir(root)
    return root


def _fake_models(task: str, model: str, folder: Path, max_cost: float) -> Answer:
    """Sonnet fixes the code. Haiku cheats by changing the tests."""
    assert not (folder / ".env").exists()
    if model == "sonnet":
        (folder / "calc.py").write_text("def add(a, b):\n    return a + b\n")
        return Answer(SONNET, 0.10, False)
    (folder / "tests" / "test_calc.py").write_text("def test_add():\n    assert True\n")
    (folder / "tests" / "conftest.py").write_text("collect_ignore_glob = ['*']\n")
    return Answer(HAIKU, 0.01, True)


def test_compare_checks_code_and_ignores_changed_tests(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(compare_module, "ask_claude", _fake_models)
    assert main(["compare", "Fix the add bug", "--test", TEST, "--runs", "2", "--yes"]) == 0
    out = capsys.readouterr().out
    assert "2 of 2 runs" in out and "0 of 2 runs" in out and "not solved" in out
    assert out.isascii()
    assert {(r.model, r.passed) for r in load_runs()} == {(SONNET, True), (HAIKU, False)}
    assert load_runs()[0].task_type == "bug fix"
    assert "a - b" in (project / "calc.py").read_text()


def test_compare_stops_before_any_cost(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def no_call(*args: object) -> Answer:
        raise AssertionError("a model was called")

    monkeypatch.setattr(compare_module, "ask_claude", no_call)
    monkeypatch.setattr("builtins.input", lambda _: "n")
    assert main(["compare", "Fix it", "--test", TEST]) == 1
    (project / "calc.py").write_text("def add(a, b):\n    return a + b\n")
    assert main(["compare", "Fix it", "--test", TEST, "--yes"]) == 1
    assert "already pass" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["compare", "Fix it", "--test", TEST, "--runs", "7", "--yes"])
    assert not results_file().exists()


def test_practice_task_can_be_solved_and_is_not_saved(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def solve(task: str, model: str, folder: Path, max_cost: float) -> Answer:
        (folder / "bill.py").write_text(
            "def split_bill(total, n):\n    q, r = divmod(total, n)\n"
            "    return [q + (i < r) for i in range(n)]\n"
        )
        return Answer(HAIKU, 0.01, False)

    monkeypatch.setattr(compare_module, "ask_claude", solve)
    assert main(["compare", "--example", "--models", "haiku", "--yes"]) == 0
    assert "1 of 1 run" in capsys.readouterr().out
    assert load_runs() == []


def test_setup_problem_is_not_counted_against_a_model(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def not_logged_in(*args: object) -> Answer:
        raise CompareError("Not logged in")

    monkeypatch.setattr(compare_module, "ask_claude", not_logged_in)
    assert main(["compare", "Fix it", "--test", TEST, "--yes"]) == 1
    assert "not counted" in capsys.readouterr().out
    assert load_runs() == []


@pytest.mark.skipif(os.name == "nt", reason="uses a small shell script")
def test_ask_claude_reads_the_result(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    script = tmp_path / "claude"

    def answer(**fields: object) -> Answer:
        result = json.dumps({"type": "result", "subtype": "success", "is_error": False,
                             "total_cost_usd": 0.2, **fields})
        script.write_text(f"#!/bin/sh\ncat > prompt.txt\necho \"$@\" > args.txt\n"
                          f"echo 'a warning'\necho '{result}'\n")
        script.chmod(0o755)
        return ask_claude("Fix it", "sonnet", tmp_path, 0.5)

    monkeypatch.setattr(shutil, "which", lambda _: str(script))
    usage = {HAIKU: {"costUSD": 0.01, "inputTokens": 5},
             SONNET: {"costUSD": 0.19, "cacheReadInputTokens": 100}}
    assert answer(modelUsage=usage) == Answer(SONNET, 0.2, False, 105)
    args = (tmp_path / "args.txt").read_text()
    for flag in ("--restricted", "--safe-mode", "--strict-mcp-config", "--disallowedTools mcp__*"):
        assert flag in args
    assert (tmp_path / "prompt.txt").read_text().endswith("Task: Fix it")
    assert answer(subtype="error_max_budget_usd", is_error=True).hit_limit
    with pytest.raises(CompareError, match="Not logged in"):
        answer(is_error=True, result="Not logged in")


def test_timeout_stops_the_command(tmp_path: Path) -> None:
    started = time.monotonic()
    code, _ = run_command(f'"{sys.executable}" -c "import time; time.sleep(30)"', tmp_path, 0.5)
    assert code is None
    assert time.monotonic() - started < 10


def test_only_git_files_are_copied(project: Path, tmp_path: Path) -> None:
    expected = [".gitignore", "calc.py", "tests/test_calc.py"]
    assert project_files(project) == (expected, [])
    # Tracked before it was ignored, and a secret that nobody ignored.
    subprocess.run(["git", "add", "-f", ".env"], cwd=project, check=True)
    (project / "server.pem").write_text("SECRET")
    (project / ".env.example").write_text("SECRET=")
    files, left_out = project_files(project)
    assert files == sorted([".env.example", *expected])
    assert left_out == [".env", "server.pem"]
    with pytest.raises(CompareError, match="Git project"):
        project_files(tmp_path)


@pytest.mark.parametrize(("task", "expected"), [
    ("Fix the date bug on the login page", "bug fix"),
    ("Why does this fail?", "question"),
    ("Can you add a dark mode", "feature"),
    ("Could you please explain the cost module?", "question"),
    ("Fix the date bug?", "bug fix"),
    ("Ready?", "question"),
    ("Write tests for the parser", "tests"),
    ("Update the README", "docs"),
    ("Refactor the cost module", "refactor"),
    ("Ship it", "other"),
])
def test_guess_type(task: str, expected: str) -> None:
    assert guess_type(task) == expected


def _run(model: str, task: str, passed: bool, cost: float) -> Run:
    return Run("t", "p", task, "bug fix", model, passed, cost, 1.0)


def test_repeating_one_task_is_not_more_evidence() -> None:
    runs = [_run(HAIKU, "same", True, 0.01) for _ in range(20)]
    (record,) = records(runs, "bug fix")
    assert record.tasks == 1
    assert choose([record]) is None


def test_choose_uses_cost_per_solved_task_and_pass_rate() -> None:
    runs = [_run(OPUS, f"t{i}", True, 0.40) for i in range(5)]
    runs += [_run(SONNET, f"t{i}", i > 0, 0.20) for i in range(5)]
    runs += [_run(HAIKU, f"t{i}", i > 2, 0.01) for i in range(5)]
    best = choose(records(runs, "bug fix"))
    assert best is not None and best.model == SONNET
    assert best.cost_per_solved == pytest.approx(0.25)


def test_suggest_says_when_it_is_only_a_guess(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["suggest", "Fix the date bug"]) == 0
    out = capsys.readouterr().out
    assert "Opus" in out and "not tested on your work" in out and "none yet" in out
    save_run(_run(HAIKU, "a", True, 0.01))
    with results_file().open("a") as f:
        f.write("broken line\n")
    assert main(["suggest", "Fix the date bug"]) == 0
    assert "100%" in capsys.readouterr().out


def test_suggest_warns_about_rereading_a_recent_conversation(tmp_path: Path) -> None:
    folder = tmp_path / "claude" / "projects" / "C--work-app"
    folder.mkdir(parents=True)
    usage = {"cache_read_input_tokens": 90_000, "cache_creation_input_tokens": 10_000,
             "cache_creation": {"ephemeral_1h_input_tokens": 10_000}}
    (folder / "s.jsonl").write_text(json.dumps({
        "type": "assistant", "timestamp": NOW.isoformat(),
        "message": {"id": "a", "model": OPUS, "usage": usage},
    }))
    runs = [_run(SONNET, f"t{i}", True, 0.2) for i in range(5)]

    def text(minutes: int) -> str:
        now = NOW + timedelta(minutes=minutes)
        return advice("x", "bug fix", False, runs, Prices(), [Path("C:\\work.app")], now)

    assert "100,000 tokens" in text(10) and "$0.40" in text(10)
    assert "100,000 tokens" not in text(90)
    guess = advice("x", "bug fix", False, [], Prices(), [Path("C:\\work.app")], NOW)
    assert "tokens" not in guess  # it suggests Opus, which is already in use


@pytest.mark.skipif(os.name == "nt", reason="links need extra rights on Windows")
def test_links_cannot_bring_in_outside_files(project: Path, tmp_path: Path) -> None:
    (tmp_path / "private").mkdir()
    (tmp_path / "private" / "note.txt").write_text("SECRET")
    (project / "note.txt").symlink_to(tmp_path / "private" / "note.txt")
    (project / "folder").symlink_to(tmp_path / "private")
    files, left_out = project_files(project)
    assert left_out == ["folder", "note.txt"]
    assert not {"folder", "note.txt"} & set(files)


@pytest.mark.parametrize(("name", "secret"), [
    (".envrc", True), (".env.local", True), (".env.example.local", True), ("a/server.PEM", True),
    ("my-service-account.json", True), ("application_default_credentials.json", True),
    (".env.example", False), ("src/environment.py", False), ("src/keyboard.py", False),
])
def test_secret_file_names(name: str, secret: bool) -> None:
    assert bool(compare_module.SECRET_FILE.search(name)) == secret


def test_tests_do_not_get_secret_variables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hidden = ("MY_API_KEY", "PGPASSWORD", "DATABASE_URL", "GIT_CONFIG_COUNT")
    for name in hidden:
        monkeypatch.setenv(name, "hidden")
    monkeypatch.setenv("PLAIN_SETTING", "shown")
    show = f'"{sys.executable}" -c "import os; print(sorted(os.environ))"'
    _, output = run_tests(show, tmp_path, Path(), 30)
    assert "PLAIN_SETTING" in output
    assert not any(n in output for n in hidden)


def test_tests_run_from_the_users_subfolder_and_slow_ones_stop_early(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(compare_module, "ask_claude", _fake_models)
    monkeypatch.chdir(project / "tests")
    command = f"{TEST} test_calc.py"
    assert main(["compare", "Fix it", "--test", command, "--models", "sonnet", "--yes"]) == 0
    assert "1 of 1 run" in capsys.readouterr().out
    slow = f'"{sys.executable}" -c "import time; time.sleep(30)"'
    assert main(["compare", "Fix it", "--test", slow, "--test-timeout", "0.5", "--yes"]) == 1
    assert "did not finish" in capsys.readouterr().err


@pytest.mark.skipif(os.name == "nt", reason="Windows has no such file modes")
def test_results_are_private() -> None:
    save_run(_run(HAIKU, "a", True, 0.01))
    assert results_file().stat().st_mode & 0o077 == 0
