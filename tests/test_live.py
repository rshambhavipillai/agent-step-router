"""Tests for src/live/ — model pool, replay, checkpoint, task selection."""

from __future__ import annotations

import json

import pandas as pd
import pytest
from src.live.checkpoint import Checkpoint
from src.live.model_pool import TIER_TO_MODEL, MockModelPool
from src.live.replay import (
    StepResult,
    batch_steps_by_model,
    estimated_cost,
    replay_trajectory,
    select_tasks,
)


def _make_step(
    benchmark: str = "bfcl",
    instance_id: str = "task_0",
    step_index: int = 1,
    total_steps: int = 3,
    target_tier_id: int = 0,
    messages_len: int = 400,
) -> dict:
    msg_text = "x" * messages_len
    return {
        "benchmark": benchmark,
        "instance_id": instance_id,
        "step_index": step_index,
        "total_steps": total_steps,
        "target_tier": {0: "low", 1: "mid", 2: "mid_high", 3: "high"}[target_tier_id],
        "target_tier_id": target_tier_id,
        "messages": [{"role": "user", "content": msg_text}],
        "functions": None,
    }


def _make_df(n_trajs: int = 5, steps_per_traj: int = 3) -> pd.DataFrame:
    rows = []
    benchmarks = ["swebench", "bfcl", "mtrag", "qmsum", "pinchbench"]
    for i in range(n_trajs):
        bm = benchmarks[i % len(benchmarks)]
        for s in range(1, steps_per_traj + 1):
            rows.append(
                _make_step(
                    benchmark=bm,
                    instance_id=f"inst_{i}",
                    step_index=s,
                    total_steps=steps_per_traj,
                    target_tier_id=s % 4,
                )
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# MockModelPool
# ---------------------------------------------------------------------------


class TestMockModelPool:
    def test_ensure_loaded(self):
        pool = MockModelPool()
        pool.ensure_loaded("low")
        assert pool.loaded_model_id == TIER_TO_MODEL["low"]

    def test_generate_returns_result(self):
        pool = MockModelPool()
        pool.ensure_loaded("high")
        result = pool.generate([{"role": "user", "content": "hello world"}])
        assert result.prompt_tokens > 0
        assert result.completion_tokens > 0
        assert isinstance(result.text, str)

    def test_generate_without_load_raises(self):
        pool = MockModelPool()
        with pytest.raises(RuntimeError, match="No model loaded"):
            pool.generate([{"role": "user", "content": "hi"}])

    def test_model_id_for_tier(self):
        pool = MockModelPool()
        assert pool.model_id_for_tier("low") == TIER_TO_MODEL["low"]
        assert pool.model_id_for_tier("mid") == pool.model_id_for_tier("mid_high")

    def test_unknown_tier_raises(self):
        pool = MockModelPool()
        with pytest.raises(ValueError, match="Unknown tier"):
            pool.model_id_for_tier("ultra")

    def test_count_tokens(self):
        pool = MockModelPool()
        pool.ensure_loaded("low")
        tokens = pool.count_tokens([{"role": "user", "content": "a" * 100}])
        assert tokens > 0


# ---------------------------------------------------------------------------
# Estimated cost
# ---------------------------------------------------------------------------


class TestEstimatedCost:
    def test_positive(self):
        cost = estimated_cost("high", 1000, 500)
        assert cost > 0

    def test_low_cheaper_than_high(self):
        cost_low = estimated_cost("low", 1000, 500)
        cost_high = estimated_cost("high", 1000, 500)
        assert cost_low < cost_high

    def test_zero_tokens(self):
        assert estimated_cost("low", 0, 0) == 0.0


# ---------------------------------------------------------------------------
# Replay
# ---------------------------------------------------------------------------


class TestReplay:
    def test_replay_with_mock(self):
        steps = [
            _make_step(step_index=1),
            _make_step(step_index=2),
            _make_step(step_index=3),
        ]
        tiers = ["low", "mid", "high"]
        pool = MockModelPool()

        results = replay_trajectory(steps, tiers, pool, "bfcl||task_0")

        assert len(results) == 3
        assert all(isinstance(r, StepResult) for r in results)
        assert results[0].tier == "low"
        assert results[1].tier == "mid"
        assert results[2].tier == "high"
        assert all(r.prompt_tokens > 0 for r in results)
        assert all(r.estimated_cost_usd > 0 for r in results)

    def test_replay_mismatched_lengths(self):
        steps = [_make_step(step_index=1)]
        tiers = ["low", "high"]
        pool = MockModelPool()

        with pytest.raises(ValueError, match="same length"):
            replay_trajectory(steps, tiers, pool, "test||t")


# ---------------------------------------------------------------------------
# Checkpoint
# ---------------------------------------------------------------------------


class TestCheckpoint:
    def test_save_and_load(self, tmp_path):
        path = tmp_path / "ckpt.jsonl"
        ckpt = Checkpoint(path)

        assert not ckpt.is_done("task_1", "router")

        steps = [
            StepResult("task_1", 1, "low", "model_a", 100, 50, 0.001),
            StepResult("task_1", 2, "high", "model_b", 200, 80, 0.005),
        ]
        ckpt.save_result("task_1", "router", steps)

        assert ckpt.is_done("task_1", "router")
        assert not ckpt.is_done("task_1", "shuffled")

        records = ckpt.load_all()
        assert len(records) == 1
        assert records[0]["total_prompt_tokens"] == 300
        assert records[0]["total_completion_tokens"] == 130

    def test_resume(self, tmp_path):
        path = tmp_path / "ckpt.jsonl"
        ckpt1 = Checkpoint(path)
        steps = [StepResult("t1", 1, "low", "m", 100, 50, 0.001)]
        ckpt1.save_result("t1", "router", steps)

        ckpt2 = Checkpoint(path)
        assert ckpt2.is_done("t1", "router")
        assert not ckpt2.is_done("t1", "shuffled")

    def test_multiple_saves(self, tmp_path):
        path = tmp_path / "ckpt.jsonl"
        ckpt = Checkpoint(path)
        for i in range(5):
            steps = [StepResult(f"t{i}", 1, "low", "m", 100, 50, 0.001)]
            ckpt.save_result(f"t{i}", "router", steps)

        assert len(ckpt.load_all()) == 5
        for i in range(5):
            assert ckpt.is_done(f"t{i}", "router")

    def test_file_is_valid_jsonl(self, tmp_path):
        path = tmp_path / "ckpt.jsonl"
        ckpt = Checkpoint(path)
        steps = [StepResult("t", 1, "low", "m", 100, 50, 0.001)]
        ckpt.save_result("t", "p1", steps)
        ckpt.save_result("t", "p2", steps)

        lines = path.read_text(encoding="utf-8").strip().split("\n")
        assert len(lines) == 2
        for line in lines:
            json.loads(line)


# ---------------------------------------------------------------------------
# Task selection
# ---------------------------------------------------------------------------


class TestSelectTasks:
    def test_selects_correct_count(self):
        df = self._full_df()
        tasks = select_tasks(df, n=30, seed=42)
        assert len(tasks) == 30

    def test_workload_distribution(self):
        df = self._full_df()
        tasks = select_tasks(df, n=30, seed=42)
        counts = {}
        for tk in tasks:
            wl = tk.split("||")[0]
            counts[wl] = counts.get(wl, 0) + 1
        assert counts.get("swebench", 0) == 10
        assert counts.get("bfcl", 0) == 8
        assert counts.get("mtrag", 0) == 6
        assert counts.get("qmsum", 0) == 4
        assert counts.get("pinchbench", 0) == 2

    def test_deterministic(self):
        df = self._full_df()
        t1 = select_tasks(df, n=30, seed=42)
        t2 = select_tasks(df, n=30, seed=42)
        assert t1 == t2

    def test_fewer_than_target(self):
        """When a workload has fewer trajectories than requested, take what's available."""
        rows = []
        for i in range(3):
            rows.append(
                _make_step(benchmark="swebench", instance_id=f"sw_{i}", total_steps=5)
            )
        df = pd.DataFrame(rows)
        tasks = select_tasks(df, n=30, seed=42)
        assert len(tasks) == 3

    @staticmethod
    def _full_df() -> pd.DataFrame:
        """Build a DataFrame with enough trajectories per workload."""
        rows = []
        workloads = {
            "swebench": (40, 8),
            "bfcl": (130, 2),
            "mtrag": (193, 1),
            "qmsum": (145, 1),
            "pinchbench": (12, 4),
        }
        for wl, (n_traj, steps) in workloads.items():
            for i in range(n_traj):
                for s in range(1, steps + 1):
                    rows.append(
                        _make_step(
                            benchmark=wl,
                            instance_id=f"{wl}_{i}",
                            step_index=s,
                            total_steps=steps,
                        )
                    )
        return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Batching
# ---------------------------------------------------------------------------


class TestBatching:
    def test_groups_by_model(self):
        steps = [
            _make_step(benchmark="bfcl", instance_id="t0", step_index=1, total_steps=3),
            _make_step(benchmark="bfcl", instance_id="t0", step_index=2, total_steps=3),
            _make_step(benchmark="bfcl", instance_id="t0", step_index=3, total_steps=3),
        ]
        df = pd.DataFrame(steps)
        tier_seqs = {
            "bfcl||t0": {
                "always_largest": ["high", "high", "high"],
                "router": ["low", "mid", "high"],
            },
        }
        batches = batch_steps_by_model(
            ["bfcl||t0"], tier_seqs, df, TIER_TO_MODEL
        )

        model_3b = TIER_TO_MODEL["low"]
        model_7b = TIER_TO_MODEL["mid"]
        model_14b = TIER_TO_MODEL["high"]

        assert model_14b in batches
        assert model_3b in batches
        assert model_7b in batches

        n_14b = len(batches[model_14b])
        assert n_14b == 4

    def test_all_entries_have_required_keys(self):
        steps = [
            _make_step(benchmark="bfcl", instance_id="t0", step_index=1, total_steps=1),
        ]
        df = pd.DataFrame(steps)
        tier_seqs = {"bfcl||t0": {"always_largest": ["high"]}}
        batches = batch_steps_by_model(["bfcl||t0"], tier_seqs, df, TIER_TO_MODEL)

        for entries in batches.values():
            for entry in entries:
                assert "task_key" in entry
                assert "policy" in entry
                assert "step_index" in entry
                assert "tier" in entry
                assert "messages" in entry
