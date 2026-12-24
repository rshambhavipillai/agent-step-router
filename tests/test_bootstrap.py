"""Tests for src/eval/bootstrap.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
from src.eval.bootstrap import bootstrap_metric
from src.eval.metrics import step_pass_rate, trajectory_pass_rate


def _make_df(n_traj: int = 20, steps_per: int = 3, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for t in range(n_traj):
        for s in range(steps_per):
            gold = rng.integers(0, 4)
            pred = rng.integers(0, 4)
            rows.append({
                "benchmark": f"bench_{t % 3}",
                "instance_id": f"inst_{t}",
                "step_index": s + 1,
                "target_tier_id": int(gold),
                "pred_tier_id": int(pred),
            })
    return pd.DataFrame(rows)


class TestBootstrapMetric:
    def test_returns_triple(self):
        df = _make_df()
        point, lo, hi = bootstrap_metric(
            df, trajectory_pass_rate, n_boot=100, seed=42
        )
        assert isinstance(point, float)
        assert isinstance(lo, float)
        assert isinstance(hi, float)

    def test_lo_le_point_le_hi(self):
        df = _make_df()
        point, lo, hi = bootstrap_metric(
            df, trajectory_pass_rate, n_boot=500, seed=42
        )
        assert lo <= point + 1e-9
        assert point <= hi + 1e-9

    def test_deterministic_with_same_seed(self):
        df = _make_df()
        r1 = bootstrap_metric(df, trajectory_pass_rate, n_boot=100, seed=42)
        r2 = bootstrap_metric(df, trajectory_pass_rate, n_boot=100, seed=42)
        assert r1 == r2

    def test_different_seed_different_ci(self):
        df = _make_df()
        r1 = bootstrap_metric(df, trajectory_pass_rate, n_boot=200, seed=42)
        r2 = bootstrap_metric(df, trajectory_pass_rate, n_boot=200, seed=99)
        assert r1[0] == r2[0]  # same point estimate
        assert r1[1] != r2[1] or r1[2] != r2[2]  # CIs differ

    def test_perfect_predictions(self):
        """When every pred >= gold, CI should be tight around 1.0."""
        df = _make_df()
        df["pred_tier_id"] = 3
        point, lo, hi = bootstrap_metric(
            df, trajectory_pass_rate, n_boot=200, seed=42
        )
        assert point == 1.0
        assert lo == 1.0
        assert hi == 1.0

    def test_works_with_step_pass_rate_wrapper(self):
        df = _make_df()

        def spr(d: pd.DataFrame) -> float:
            return step_pass_rate(d["pred_tier_id"].values, d["target_tier_id"].values)

        point, lo, hi = bootstrap_metric(df, spr, n_boot=100, seed=42)
        assert 0.0 <= lo <= hi <= 1.0
