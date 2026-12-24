"""Tests for routing evaluation metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from src.eval.metrics import (
    cost_savings_percent,
    exact_match_rate,
    step_pass_rate,
    trajectory_pass_rate,
    under_provision_rate,
)


class TestStepPassRate:
    def test_all_pass(self):
        assert step_pass_rate(np.array([3, 3, 3]), np.array([0, 1, 2])) == 1.0

    def test_none_pass(self):
        assert step_pass_rate(np.array([0, 0, 0]), np.array([1, 2, 3])) == 0.0

    def test_exact_match_passes(self):
        assert step_pass_rate(np.array([2]), np.array([2])) == 1.0

    def test_penalty_direction(self):
        """pred < gold is a failure (CLAUDE.md trap #5)."""
        assert step_pass_rate(np.array([0]), np.array([3])) == 0.0
        assert step_pass_rate(np.array([3]), np.array([0])) == 1.0


class TestTrajectoryPassRate:
    def _make_df(self, benchmarks, instance_ids, preds, golds):
        return pd.DataFrame({
            "benchmark": benchmarks,
            "instance_id": instance_ids,
            "pred_tier_id": preds,
            "target_tier_id": golds,
        })

    def test_all_trajectories_pass(self):
        df = self._make_df(
            ["a", "a", "b"], ["t1", "t1", "t2"], [3, 3, 3], [0, 1, 2]
        )
        assert trajectory_pass_rate(df) == 1.0

    def test_one_step_fails_kills_trajectory(self):
        df = self._make_df(
            ["a", "a"], ["t1", "t1"], [3, 0], [0, 3]
        )
        assert trajectory_pass_rate(df) == 0.0

    def test_mixed(self):
        df = self._make_df(
            ["a", "a", "b", "b"], ["t1", "t1", "t2", "t2"],
            [3, 3, 0, 3], [0, 1, 3, 0],
        )
        # t1: both pass. t2: step 0 fails (pred=0 < gold=3)
        assert trajectory_pass_rate(df) == 0.5

    def test_traj_pass_le_step_pass(self):
        """Trajectory pass rate <= step pass rate by construction."""
        df = self._make_df(
            ["a", "a", "b", "b"], ["t1", "t1", "t2", "t2"],
            [3, 0, 3, 3], [0, 3, 0, 1],
        )
        sp = step_pass_rate(df["pred_tier_id"].values, df["target_tier_id"].values)
        tp = trajectory_pass_rate(df)
        assert tp <= sp


class TestExactMatchRate:
    def test_perfect(self):
        assert exact_match_rate(np.array([0, 1, 2, 3]), np.array([0, 1, 2, 3])) == 1.0

    def test_none(self):
        assert exact_match_rate(np.array([3, 3, 3]), np.array([0, 1, 2])) == 0.0


class TestCostSavings:
    def test_oracle_gets_100(self):
        assert cost_savings_percent(100.0, 10.0, 10.0) == 100.0

    def test_always_high_gets_0(self):
        assert cost_savings_percent(100.0, 100.0, 10.0) == 0.0

    def test_no_headroom_returns_nan(self):
        result = cost_savings_percent(10.0, 10.0, 10.0)
        assert np.isnan(result)

    def test_worse_than_baseline_negative(self):
        result = cost_savings_percent(100.0, 150.0, 10.0)
        assert result < 0


class TestUnderProvision:
    def test_all_over(self):
        assert under_provision_rate(np.array([3, 3]), np.array([0, 1])) == 0.0

    def test_all_under(self):
        assert under_provision_rate(np.array([0, 0]), np.array([1, 2])) == 1.0
