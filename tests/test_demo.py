"""Tests for the demo app data loading and chart generation."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from demo.app import (
    ASSISTANTS,
    EXAMPLES,
    MODELS,
    POLICY_NAMES,
    RACE,
    ROUTES,
    SECTIONS,
    STAGES,
    format_reference,
    load_live_steps,
    load_policies,
    load_requests,
    monthly_costs,
    race_page,
    route,
    verdict,
)
from scripts.analyze_race import FALLBACK, summarise
from scripts.generate_chart import generate_chart

APP_PATH = Path(__file__).resolve().parent.parent / "demo" / "app.py"
RACE_DIR = APP_PATH.parent.parent / "results" / "race"


def _step(model: str, step: int, exact: bool, status: str = "ok") -> dict:
    return {"model": model, "task": "t1", "step": step, "status": status,
            "right_tool": exact, "exact_call": exact}


class TestLiveSteps:
    def test_skips_unfinished_steps_and_blank_lines(self, tmp_path: Path) -> None:
        path = tmp_path / "steps.jsonl"
        rows = [_step("3B", 1, True), _step("3B", 2, False, status="too_long")]
        path.write_text("\n\n".join(json.dumps(r) for r in rows), encoding="utf-8")
        assert load_live_steps(path)["step"].tolist() == [1]

    def test_saved_results_have_every_model_for_every_step(self) -> None:
        counts = load_live_steps().groupby(["task", "step"])["model"].nunique()
        assert (counts == len(MODELS)).all()


def test_verdict_and_reference_format() -> None:
    assert verdict(True, True) == "Matched the expected action"
    assert verdict(True, False) == "Right tool, different details"
    assert verdict(False, False) == "Different action"
    assert json.loads(format_reference([["f", '{"a": 1}']])) == [
        {"name": "f", "arguments": {"a": 1}}
    ]


def test_load_policies_uses_saved_table() -> None:
    df = load_policies()
    assert set(df["Approach"]) == set(POLICY_NAMES.values())
    assert df["Tasks passed (%)"].between(0, 100).all()


def test_every_step_has_a_request() -> None:
    steps = load_live_steps()
    assert set(load_requests()) == set(zip(steps["task"], steps["step"], strict=True))


def test_example_claims_match_the_saved_answers() -> None:
    steps = load_live_steps().set_index(["task", "step", "model"])
    correct = {
        "Buy shares": {"14B"},
        "Cancel a trip": {"3B", "7B", "14B"},
        "Report a problem": {"14B"},
        "Compare two files": {"14B"},
        "Count words": {"7B"},
    }
    for e in EXAMPLES:
        matched = {m for m in MODELS if steps.loc[(e.task, e.step, m), "exact_call"]}
        assert matched == correct[e.title], e.title
        assert set(e.summaries) == set(MODELS)
    shares = EXAMPLES[0]
    assert "150.5" in steps.loc[(shares.task, shares.step, "3B"), "reply"]
    assert "182.5" in steps.loc[(shares.task, shares.step, "7B"), "reply"]


def test_route_counts_task_words_and_caps_long_text() -> None:
    plain = route("Hello there", "tools", "start")
    assert plain["extra_words"] == 0 and plain["has_code"] == 0
    assert route("Fix the bug", "tools", "start")["extra_words"] == 2
    assert route("```x```", "tools", "start")["has_code"] == 1
    assert route("fix " * 150, "tools", "start")["extra_words"] == 30


def test_playground_decisions_are_complete_and_follow_the_rule() -> None:
    grid = pd.read_csv(APP_PATH.parent.parent / "results" / "playground.csv")
    assert set(grid["assistant"]) == set(ASSISTANTS)
    assert set(grid["stage"]) == set(STAGES)
    assert set(grid["tier"]) <= set(ROUTES)
    assert not grid.duplicated(["assistant", "stage", "extra_words", "has_code"]).any()
    clear = (grid["small_is_enough_%"] - grid["confidence_needed_%"]).abs() > 0.1
    confident = grid["small_is_enough_%"] >= grid["confidence_needed_%"]
    assert ((grid["tier"] == "low") == confident)[clear].all()


def test_app_runs_without_errors() -> None:
    testing = pytest.importorskip("streamlit.testing.v1")
    app = testing.AppTest.from_file(APP_PATH, default_timeout=60).run()
    assert not app.exception
    app.toggle(key="browse").set_value(True).run()
    assert not app.exception
    app.text_area(key="text_tools").set_value("Fix the bug").run()
    assert not app.exception
    for section in SECTIONS:
        app.button_group(key="section").set_value(section).run()
        assert not app.exception, section


def _race_records() -> list[dict]:
    return json.loads((RACE_DIR / "harder_results.json").read_text(encoding="utf-8"))


def test_race_texts_match_the_recorded_attempts() -> None:
    records = _race_records()
    assert {r["name"] for r in records} == set(RACE)
    failed = {(r["alias"], r["name"]) for r in records if not r["passed"]}
    assert failed == {("haiku", "Trip through several models"), ("haiku", "Honest confidence")}


def test_race_page_contains_data_and_cannot_be_broken_by_it() -> None:
    records = _race_records()
    records[0]["diff"] = "</script><b>"
    page = race_page(records)
    assert "/*DATA*/" not in page and page.count("</script>") == 1
    assert race_page(_race_records()).count('"passed": true') == 13


def test_race_summary_is_up_to_date_and_retries_only_failed_tasks() -> None:
    saved = pd.read_csv(RACE_DIR / "race_summary.csv")
    pd.testing.assert_frame_equal(summarise(_race_records()), saved, check_dtype=False)
    records = [
        {"name": n, "alias": a, "passed": ok, "cost": c, "seconds": 1.0}
        for n, haiku_ok in (("easy", True), ("hard", False))
        for a, ok, c in (("haiku", haiku_ok, 0.1), ("sonnet", True, 1.0), ("opus", True, 5.0))
    ]
    row = summarise(records).set_index("strategy").loc[FALLBACK]
    assert (row["solved"], row["cost_usd"], row["seconds"]) == (2, 1.2, 3.0)


def test_monthly_costs_grow_with_the_number_of_tasks() -> None:
    small, large = monthly_costs(10)["Cost per month"], monthly_costs(100)["Cost per month"]
    assert large.tolist() == pytest.approx((small * 10).tolist())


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
