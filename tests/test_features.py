"""Tests for src/router/features.py."""

from __future__ import annotations

import pandas as pd
import pytest
from src.router.features import (
    FEATURE_NAMES,
    context_size,
    extract_features,
    output_format,
    reasoning_depth,
    step_position,
    tool_call_count,
)


def _make_row(
    messages: list[dict] | None = None,
    functions: list[dict] | None = None,
    step_index: int = 1,
) -> pd.Series:
    return pd.Series({
        "messages": messages or [{"role": "user", "content": "hello"}],
        "functions": functions,
        "step_index": step_index,
        "benchmark": "test",
        "instance_id": "i1",
        "target_tier_id": 0,
    })


def _make_df(n: int = 5) -> pd.DataFrame:
    rows = []
    for i in range(n):
        rows.append({
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": f"fix this bug in function foo_{i}"},
                {
                    "role": "assistant",
                    "content": "Sure",
                    "tool_calls": [{"id": "tc1", "function": {"name": "run"}}],
                },
            ],
            "functions": None,
            "step_index": i + 1,
            "benchmark": "test",
            "instance_id": f"inst_{i}",
            "target_tier_id": i % 4,
        })
    return pd.DataFrame(rows)


class TestContextSize:
    def test_empty_messages(self):
        assert context_size([]) == 0.0

    def test_log_scaled(self):
        msgs = [{"role": "user", "content": "a" * 1000}]
        val = context_size(msgs)
        assert val > 0
        assert val < 1000

    def test_increases_with_content(self):
        small = context_size([{"role": "user", "content": "hi"}])
        big = context_size([{"role": "user", "content": "hi " * 500}])
        assert big > small


class TestToolCallCount:
    def test_no_tool_calls(self):
        msgs = [{"role": "user", "content": "hello"}]
        assert tool_call_count(msgs) == 0

    def test_counts_tool_calls(self):
        msgs = [
            {"role": "assistant", "tool_calls": [{"id": "1"}, {"id": "2"}]},
            {"role": "assistant", "tool_calls": [{"id": "3"}]},
        ]
        assert tool_call_count(msgs) == 3


class TestReasoningDepth:
    def test_no_keywords(self):
        msgs = [{"role": "user", "content": "hello world"}]
        assert reasoning_depth(msgs) == 0

    def test_finds_keywords(self):
        msgs = [{"role": "user", "content": "think carefully and analyze the code"}]
        count = reasoning_depth(msgs)
        assert count >= 3  # think, carefully, analyze

    def test_ignores_tool_role(self):
        msgs = [{"role": "tool", "content": "think carefully debug fix"}]
        assert reasoning_depth(msgs) == 0


class TestOutputFormat:
    def test_plain_text(self):
        msgs = [{"role": "user", "content": "summarise this"}]
        assert output_format(msgs, None) == 0

    def test_code_backticks(self):
        msgs = [{"role": "user", "content": "```python\nprint('hi')\n```"}]
        assert output_format(msgs, None) == 1

    def test_functions_present(self):
        msgs = [{"role": "user", "content": "call the api"}]
        assert output_format(msgs, [{"name": "get_weather"}]) == 1

    def test_def_keyword(self):
        msgs = [{"role": "user", "content": "def foo():"}]
        assert output_format(msgs, None) == 1


class TestStepPosition:
    def test_step_one(self):
        assert step_position(1) == pytest.approx(0.1)

    def test_clipped_at_ten(self):
        assert step_position(15) == pytest.approx(1.0)

    def test_step_five(self):
        assert step_position(5) == pytest.approx(0.5)


class TestExtractFeatures:
    def test_shape_and_columns(self):
        df = _make_df(10)
        features = extract_features(df)
        assert features.shape == (10, 5)
        assert list(features.columns) == FEATURE_NAMES

    def test_no_nan(self):
        df = _make_df(10)
        features = extract_features(df)
        assert not features.isna().any().any()

    def test_all_nonnegative(self):
        df = _make_df(10)
        features = extract_features(df)
        assert (features >= 0).all().all()

    def test_no_metadata_columns(self):
        df = _make_df(5)
        features = extract_features(df)
        forbidden = {"benchmark", "scenario", "instance_id", "total_steps", "notes", "id"}
        assert forbidden.isdisjoint(set(features.columns))

    def test_index_matches_input(self):
        df = _make_df(5)
        df.index = [10, 20, 30, 40, 50]
        features = extract_features(df)
        assert list(features.index) == [10, 20, 30, 40, 50]
