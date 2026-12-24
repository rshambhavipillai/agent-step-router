"""Tests for the demo app data loading and chart generation."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from demo.app import (
    checkpoint_to_summary,
    checkpoint_trajectory_detail,
    load_checkpoint,
    load_static_results,
)
from scripts.generate_chart import generate_chart


def _make_checkpoint_record(
    task_key: str = "bfcl||test_task",
    policy: str = "router",
    n_steps: int = 3,
) -> dict:
    steps = [
        {
            "task_key": task_key,
            "step_index": i + 1,
            "tier": "low" if i % 2 == 0 else "high",
            "model_id": "mock-model",
            "prompt_tokens": 1000 * (i + 1),
            "completion_tokens": 100,
            "estimated_cost_usd": 0.01 * (i + 1),
        }
        for i in range(n_steps)
    ]
    return {
        "task_key": task_key,
        "policy": policy,
        "steps": steps,
        "total_prompt_tokens": sum(s["prompt_tokens"] for s in steps),
        "total_completion_tokens": sum(s["completion_tokens"] for s in steps),
        "estimated_cost_usd": sum(s["estimated_cost_usd"] for s in steps),
    }


class TestLoadCheckpoint:
    def test_missing_file_returns_empty(self, tmp_path: Path) -> None:
        result = load_checkpoint(tmp_path / "nonexistent.jsonl")
        assert result == []

    def test_loads_jsonl(self, tmp_path: Path) -> None:
        path = tmp_path / "ckpt.jsonl"
        rec1 = _make_checkpoint_record("t1", "router")
        rec2 = _make_checkpoint_record("t1", "always_largest")
        path.write_text(
            json.dumps(rec1) + "\n" + json.dumps(rec2) + "\n",
            encoding="utf-8",
        )
        records = load_checkpoint(path)
        assert len(records) == 2
        assert records[0]["task_key"] == "t1"
        assert records[1]["policy"] == "always_largest"

    def test_skips_blank_lines(self, tmp_path: Path) -> None:
        path = tmp_path / "ckpt.jsonl"
        rec = _make_checkpoint_record()
        path.write_text(
            "\n" + json.dumps(rec) + "\n\n",
            encoding="utf-8",
        )
        assert len(load_checkpoint(path)) == 1


class TestLoadStaticResults:
    def test_missing_file_returns_empty(self, tmp_path: Path) -> None:
        result = load_static_results(tmp_path / "nope.csv")
        assert result.empty

    def test_loads_csv(self, tmp_path: Path) -> None:
        path = tmp_path / "results.csv"
        df = pd.DataFrame({"policy": ["a", "b"], "cost": [1.0, 2.0]})
        df.to_csv(path, index=False)
        loaded = load_static_results(path)
        assert len(loaded) == 2
        assert list(loaded["policy"]) == ["a", "b"]


class TestCheckpointToSummary:
    def test_empty_returns_empty(self) -> None:
        assert checkpoint_to_summary([]).empty

    def test_aggregates_by_policy(self) -> None:
        records = [
            _make_checkpoint_record("t1", "router", 3),
            _make_checkpoint_record("t2", "router", 2),
            _make_checkpoint_record("t1", "always_largest", 3),
        ]
        summary = checkpoint_to_summary(records)
        assert set(summary["policy"]) == {"router", "always_largest"}
        router_row = summary[summary["policy"] == "router"].iloc[0]
        assert router_row["tasks"] == 2
        assert router_row["total_steps"] == 5


class TestCheckpointTrajectoryDetail:
    def test_builds_step_table(self) -> None:
        records = [
            _make_checkpoint_record("t1", "router", 2),
            _make_checkpoint_record("t1", "always_largest", 2),
        ]
        detail = checkpoint_trajectory_detail(records, "t1")
        assert len(detail) == 2
        assert "router_tier" in detail.columns
        assert "always_largest_tier" in detail.columns

    def test_missing_task_returns_empty(self) -> None:
        records = [_make_checkpoint_record("t1", "router")]
        assert checkpoint_trajectory_detail(records, "t2").empty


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
