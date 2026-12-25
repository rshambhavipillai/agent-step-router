"""Tests for the demo app data loading and chart generation."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from demo.app import (
    MODELS,
    POLICY_NAMES,
    disagreements,
    first_example,
    format_reference,
    load_live_steps,
    load_policies,
    verdict,
)
from scripts.generate_chart import generate_chart

APP_PATH = Path(__file__).resolve().parent.parent / "demo" / "app.py"


def _step(model: str, step: int, exact: bool, status: str = "ok") -> dict:
    return {"model": model, "task": "t1", "step": step, "status": status,
            "right_tool": exact, "exact_call": exact}


class TestLiveSteps:
    def test_skips_unfinished_steps_and_blank_lines(self, tmp_path: Path) -> None:
        path = tmp_path / "steps.jsonl"
        rows = [_step("3B", 1, True), _step("3B", 2, False, status="too_long")]
        path.write_text("\n\n".join(json.dumps(r) for r in rows), encoding="utf-8")
        assert load_live_steps(path)["step"].tolist() == [1]

    def test_disagreements_keeps_only_mixed_steps(self) -> None:
        df = pd.DataFrame([
            _step("3B", 1, True), _step("14B", 1, True),
            _step("3B", 2, False), _step("14B", 2, True),
        ])
        assert set(disagreements(df)["step"]) == {2}

    def test_first_example_prefers_14b_right_and_3b_wrong(self) -> None:
        df = pd.DataFrame([
            _step("3B", 1, True), _step("14B", 1, True),
            _step("3B", 2, False), _step("14B", 2, True),
        ])
        assert first_example(df) == ("t1", 2)

    def test_saved_results_have_every_model_for_every_step(self) -> None:
        counts = load_live_steps().groupby(["task", "step"])["model"].nunique()
        assert (counts == len(MODELS)).all()


def test_verdict_and_reference_format() -> None:
    assert verdict(True, True) == "Same tool, same arguments"
    assert verdict(True, False) == "Same tool, different arguments"
    assert verdict(False, False) == "Different tool or no valid call"
    assert json.loads(format_reference([["f", '{"a": 1}']])) == [
        {"name": "f", "arguments": {"a": 1}}
    ]


def test_load_policies_uses_saved_table() -> None:
    df = load_policies()
    assert set(df["Policy"]) == set(POLICY_NAMES.values())
    assert df["Tasks fully passed (%)"].between(0, 100).all()


def test_app_runs_without_errors() -> None:
    testing = pytest.importorskip("streamlit.testing.v1")
    app = testing.AppTest.from_file(APP_PATH, default_timeout=60).run()
    assert not app.exception
    app.toggle[0].set_value(False).run()
    assert not app.exception


class TestGenerateChart:
    def test_produces_png(self, tmp_path: Path) -> None:
        csv_path = tmp_path / "router_table.csv"
        df = pd.DataFrame({
            "policy": ["always_high", "lgbm", "oracle"],
            "traj_pass_rate": [1.0, 0.83, 1.0],
            "cost_aware_usd": [4.83, 1.82, 1.91],
            "subset": ["all", "all", "all"],
        })
        df.to_csv(csv_path, index=False)

        out_path = tmp_path / "chart.png"
        generate_chart(csv_path, out_path)
        assert out_path.exists()
        assert out_path.stat().st_size > 0

    def test_handles_missing_policies(self, tmp_path: Path) -> None:
        csv_path = tmp_path / "table.csv"
        df = pd.DataFrame({
            "policy": ["custom_policy"],
            "traj_pass_rate": [0.9],
            "cost_aware_usd": [3.0],
            "subset": ["all"],
        })
        df.to_csv(csv_path, index=False)

        out_path = tmp_path / "chart.png"
        generate_chart(csv_path, out_path)
        assert out_path.exists()
