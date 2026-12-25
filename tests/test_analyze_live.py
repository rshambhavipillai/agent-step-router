"""Tests for the analysis of real model runs."""

import json

import pandas as pd
from scripts.analyze_live import bootstrap_ci, load_steps, summarise


def _write(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")


def _row(model, task, step, ok=True, status="ok"):
    return {"model": model, "task": task, "step": step, "status": status,
            "right_tool": ok, "exact_call": ok}


def test_only_steps_completed_by_all_models_are_kept(tmp_path):
    rows = [_row(m, "multi_turn_base_1", 1) for m in ("3B", "7B", "14B")]
    rows += [_row("3B", "multi_turn_base_1", 2), _row("7B", "multi_turn_base_1", 2),
             _row("14B", "multi_turn_base_1", 2, status="too_long")]
    _write(tmp_path / "s.jsonl", rows)
    df = load_steps(tmp_path / "s.jsonl")
    assert set(df["step"]) == {1}


def test_base_and_long_context_share_a_scenario_and_gap_is_paired(tmp_path):
    rows = []
    for task in ("multi_turn_base_7", "multi_turn_long_context_7"):
        rows += [_row("3B", task, 1, ok=False), _row("7B", task, 1), _row("14B", task, 1)]
    _write(tmp_path / "s.jsonl", rows)
    s = summarise(load_steps(tmp_path / "s.jsonl")).set_index("model")
    assert (s["scenarios"] == 1).all()
    assert s.loc["3B", "exact_call_gap"] == -100
    assert s.loc["7B", "exact_call_gap"] == 0


def test_bootstrap_ci_contains_mean():
    lo, hi = bootstrap_ci(pd.Series([0.0, 1.0] * 20), pd.Series(range(40)))
    assert lo < 0.5 < hi
