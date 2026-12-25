"""Tests for the switchcheck command-line tool."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from switchcheck.cli import EXAMPLE, main, session_report
from switchcheck.judge import Prices, cache_lost, if_stayed, judge, whole_session_cost
from switchcheck.logs import Session, Step, find_sessions, read_session

OPUS, HAIKU, SONNET = "claude-opus-5-6", "claude-haiku-5-5", "claude-sonnet-5-6"
START = datetime(2026, 12, 1, tzinfo=UTC)


def _step(model: str, minute: float, read: int, write: int, output: int = 100) -> Step:
    return Step(model, START + timedelta(minutes=minute), 0, read, write, 0, output)


def _line(msg_id: str, output: int, model: str = OPUS, **extra: object) -> str:
    usage = {"input_tokens": 1, "cache_read_input_tokens": 10,
             "cache_creation_input_tokens": 30, "output_tokens": output,
             "cache_creation": {"ephemeral_1h_input_tokens": 20}}
    message = {"id": msg_id, "model": model, "usage": usage, "content": "secret text"}
    return json.dumps({"type": "assistant", "timestamp": "2026-12-01T09:00:00.123Z",
                       "message": message, **extra})


def test_reader_removes_repeats_subagents_and_broken_lines(tmp_path: Path) -> None:
    log = tmp_path / "s.jsonl"
    log.write_text("\n".join([
        _line("a", 1), _line("a", 50), "{broken", '{"type": "user"}', "[]",
        _line("b", 5, isSidechain=True), _line("c", 5, model="<synthetic>"),
    ]), encoding="utf-8")
    (step,) = read_session(log).steps
    assert (step.output, step.read, step.write_5m, step.write_1h) == (50, 10, 10, 20)


def test_prices_match_exact_models_only() -> None:
    prices = Prices()
    assert prices.name("claude-haiku-4-5-20251001") == "Haiku 4.5"
    assert prices.name("claude-opus-5-6[1m]") == "Opus 5.6"
    assert prices.find("claude-opus-5-99") is None
    assert prices.name("other-model") == "other-model"


def test_cost_and_long_prompt_price() -> None:
    prices = Prices()
    million = Step(OPUS, None, 1_000_000, 1_000_000, 1_000_000, 1_000_000, 1_000_000)
    assert prices.cost(million) == pytest.approx(4 + 0.2 + 5 + 8 + 20)
    assert prices.cost(_step(HAIKU, 0, 100_000, 0, 0)) == pytest.approx(0.001)
    assert prices.cost(_step(HAIKU, 0, 200_000, 0, 0)) == pytest.approx(0.01)


def test_one_way_switch_matches_hand_calculation() -> None:
    steps = [_step(OPUS, 0, 0, 100_000), _step(SONNET, 1, 0, 101_000, 1_000)]
    (switch,) = judge(steps, Prices())
    stayed = (100_000 * 0.2 + 1_000 * 5 + 1_000 * 20) / 1e6
    actual = (101_000 * 2.5 + 1_000 * 10) / 1e6
    assert switch.saved == pytest.approx(stayed - actual)
    assert switch.saved < 0 and switch.cheaper_model
    assert switch.reloaded_tokens == 100_000


def test_trip_and_return_is_one_switch() -> None:
    steps = [
        _step(OPUS, 0, 0, 50_000), _step(SONNET, 1, 0, 51_000), _step(SONNET, 2, 51_000, 1_000),
        _step(OPUS, 3, 50_000, 3_000), _step(OPUS, 4, 53_000, 500),
    ]
    (switch,) = judge(steps, Prices())
    assert (switch.first_step, switch.last_step, switch.returned) == (2, 3, True)
    assert switch.reloaded_tokens == 50_000 + 2_000


def test_staying_does_not_help_when_cache_expired_or_history_shrank() -> None:
    before = _step(OPUS, 0, 0, 50_000)
    late, short = _step(SONNET, 6, 0, 51_000), _step(SONNET, 1, 0, 20_000)
    assert if_stayed(before, late) == late
    assert if_stayed(before, short) == short
    assert (cache_lost(before, late), cache_lost(before, short)) == ("expired", "shortened")
    (switch,) = judge([before, late], Prices())
    assert switch.reloaded_tokens == 0 and switch.cache_lost == "expired"


def test_report_explains_an_expired_cache(tmp_path: Path) -> None:
    steps = [_step(OPUS, 0, 0, 50_000), _step(HAIKU, 90, 0, 51_000)]
    report = session_report(Session(tmp_path / "s.jsonl", steps, 0), Prices())
    assert "Switch 1: after a long break" in report


def test_whole_session_on_one_model_keeps_its_cache() -> None:
    steps = [_step(OPUS, 0, 0, 100_000), _step(SONNET, 1, 0, 101_000)]
    expected = (100_000 * 5 + 100 * 20 + 100_000 * 0.2 + 1_000 * 5 + 100 * 20) / 1e6
    assert whole_session_cost(steps, OPUS, Prices()) == pytest.approx(expected)
    assert whole_session_cost(steps, "new-model", Prices()) is None


def test_unknown_price_is_reported_not_guessed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    log = tmp_path / "s.jsonl"
    log.write_text(_line("a", 1) + "\n" + _line("b", 1, model="new-model"), encoding="utf-8")
    assert main([str(log)]) == 0
    out = capsys.readouterr().out
    assert "new-model" in out and "price unknown" in out
    assert "secret" not in out


def test_finds_logs_and_handles_a_missing_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    assert main([]) == 1
    assert "--example" in capsys.readouterr().err
    folder = tmp_path / "projects" / "my-project"
    (folder / "s1" / "subagents").mkdir(parents=True)
    (folder / "s1" / "subagents" / "agent-1.jsonl").write_text(_line("x", 1))
    (folder / "s1.jsonl").write_text(EXAMPLE.read_text())
    assert find_sessions(tmp_path / "projects") == [folder / "s1.jsonl"]
    assert main(["--all"]) == 0
    assert "1 with a model switch" in capsys.readouterr().out


def test_example_output_is_plain_ascii_for_windows(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--example"]) == 0
    out = capsys.readouterr().out
    assert out.isascii()
    assert "Opus 5.6 -> Haiku 5.5 -> back" in out
