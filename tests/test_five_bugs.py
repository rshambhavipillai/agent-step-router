"""Five bugs found while testing `switchcheck compare` on this project."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from src.eval.bootstrap import bootstrap_metric
from src.router.features import tool_call_count
from switchcheck.cli import all_report
from switchcheck.judge import Prices
from switchcheck.logs import read_session
from switchcheck.results import guess_type

USAGE = {"input_tokens": 1000, "output_tokens": 10}


def _write_log(path: Path, messages: list[object]) -> Path:
    lines = [json.dumps({"type": "assistant", "message": m}) for m in messages]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def test_bug1_missing_tool_calls_count_as_zero() -> None:
    messages = [
        {"role": "assistant", "tool_calls": None},
        {"role": "user"},
        {"role": "assistant", "tool_calls": [{"id": "a"}, {"id": "b"}]},
    ]
    assert tool_call_count(messages) == 2


def test_bug2_log_line_with_a_text_message_is_skipped(tmp_path: Path) -> None:
    good = {"id": "a", "model": "m", "usage": USAGE}
    log = _write_log(tmp_path / "s.jsonl", ["plain text", good, ["a", "list"]])
    assert [s.model for s in read_session(log).steps] == ["m"]


@pytest.mark.parametrize(("task", "expected"), [
    ("The login page is not working", "bug fix"),
    ("Export doesn't work on Windows", "bug fix"),
    ("The build stopped working after the update", "bug fix"),
    ("Search does not work with capital letters", "bug fix"),
    ("How does the router work?", "question"),
    ("Add a page that shows working hours", "feature"),
    ("Refactor the code that works with dates", "refactor"),
])
def test_bug3_not_working_is_a_bug(task: str, expected: str) -> None:
    assert guess_type(task) == expected


@pytest.mark.parametrize(("models", "expected"), [
    (["new-model-x", "new-model-y"], "price unknown"),
    (["claude-haiku-5-5", "claude-opus-5-6"], "none"),
    (["claude-opus-5-6", "claude-haiku-5-5"], "saved"),
])
def test_bug4_unknown_price_is_not_called_none(
    tmp_path: Path, models: list[str], expected: str
) -> None:
    messages = [{"id": str(i), "model": m, "usage": USAGE} for i, m in enumerate(models)]
    log = _write_log(tmp_path / "s.jsonl", messages)
    row = next(x for x in all_report([log], Prices()).splitlines() if str(log) in x)
    assert expected in row.replace(str(log), "")


def test_bug5_repeated_index_gives_the_same_interval() -> None:
    clean = pd.DataFrame({
        "benchmark": "b",
        "instance_id": [f"t{i // 2}" for i in range(20)],
        "value": [float(i % 7) for i in range(20)],
    })
    repeated = pd.concat([clean.iloc[:10], clean.iloc[10:].reset_index(drop=True)])

    def mean(df: pd.DataFrame) -> float:
        return float(df["value"].mean())

    assert bootstrap_metric(repeated, mean, n_boot=50) == bootstrap_metric(clean, mean, n_boot=50)
