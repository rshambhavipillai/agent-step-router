"""Tests for src/router/policies.py — switching-aware policy."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from src.router.cost import per_step_saving, round_trip_switch_cost
from src.router.policies import SwitchingAwarePolicy, shuffled_control


def _make_df(n: int = 5, messages_len: int = 4000) -> pd.DataFrame:
    """Helper: build a minimal DataFrame with messages of a given char length."""
    msg_text = "x" * messages_len
    rows = []
    for i in range(n):
        rows.append({
            "messages": [{"role": "user", "content": msg_text}],
            "benchmark": "test",
            "instance_id": "inst_0",
            "step_index": i + 1,
            "target_tier_id": 0,
        })
    return pd.DataFrame(rows)


class TestSwitchingAwarePolicy:
    def test_no_switch_when_tiers_match(self):
        preds = np.array([3, 3, 3, 3, 3])
        df = _make_df(5)
        policy = SwitchingAwarePolicy(h=1)
        result = policy.apply(preds, df)
        np.testing.assert_array_equal(result, preds)

    def test_always_upgrades_for_quality(self):
        """Upgrading from low to high must always happen, regardless of h or context."""
        preds = np.array([0, 3, 0, 3, 0])
        df = _make_df(5, messages_len=400_000)
        policy = SwitchingAwarePolicy(h=1, context_tokens=1_000_000)
        result = policy.apply(preds, df)
        assert result[1] == 3
        assert result[3] == 3

    def test_suppresses_expensive_downgrade(self):
        """At very high context and h=1, switching high->low costs more than 1 step saves."""
        preds = np.array([3, 0, 0, 0, 3])
        df = _make_df(5)
        policy = SwitchingAwarePolicy(h=1, context_tokens=200_000)
        result = policy.apply(preds, df)
        assert result[1] == 3, "Should suppress the downgrade at high context, h=1"

    def test_allows_cheap_downgrade(self):
        """At small context and large h, switching high->low should be allowed."""
        preds = np.array([3, 0, 0, 0, 0])
        df = _make_df(5)
        policy = SwitchingAwarePolicy(h=20, context_tokens=1_000)
        result = policy.apply(preds, df)
        assert result[1] == 0, "Should allow the downgrade at low context, large h"

    def test_output_shape_and_dtype(self):
        preds = np.array([3, 0, 1, 2, 0])
        df = _make_df(5)
        policy = SwitchingAwarePolicy(h=5)
        result = policy.apply(preds, df)
        assert len(result) == 5
        assert set(result).issubset({0, 1, 2, 3})

    def test_deterministic(self):
        preds = np.array([3, 0, 1, 2, 0])
        df = _make_df(5)
        policy = SwitchingAwarePolicy(h=3, context_tokens=5000)
        r1 = policy.apply(preds, df)
        r2 = policy.apply(preds, df)
        np.testing.assert_array_equal(r1, r2)

    def test_breakeven_h_at_20k_context(self):
        """CLAUDE.md regression: high->low break-even h at 20k context is ~6."""
        ctx = 20_000
        rt = round_trip_switch_cost("high", "low", ctx)
        saving = per_step_saving("high", "low", ctx)
        h_breakeven = rt / saving
        assert 5 < h_breakeven < 7, f"Expected ~6, got {h_breakeven:.1f}"

        preds = np.array([3, 0, 0, 0, 0, 0, 0, 0])
        df = _make_df(8)

        policy_h5 = SwitchingAwarePolicy(h=5, context_tokens=ctx)
        r5 = policy_h5.apply(preds, df)
        assert r5[1] == 3, "h=5 < breakeven ~6: should suppress the downgrade"

        policy_h7 = SwitchingAwarePolicy(h=7, context_tokens=ctx)
        r7 = policy_h7.apply(preds, df)
        assert r7[1] == 0, "h=7 > breakeven ~6: should allow the downgrade"


class TestCostHelpers:
    def test_round_trip_switch_cost_positive(self):
        cost = round_trip_switch_cost("high", "low", 20_000)
        assert cost > 0

    def test_round_trip_symmetric(self):
        ab = round_trip_switch_cost("high", "low", 10_000)
        ba = round_trip_switch_cost("low", "high", 10_000)
        assert ab == pytest.approx(ba)

    def test_per_step_saving_high_to_low_positive(self):
        saving = per_step_saving("high", "low", 10_000)
        assert saving > 0, "Downgrading from high to low should save money"

    def test_per_step_saving_low_to_high_negative(self):
        saving = per_step_saving("low", "high", 10_000)
        assert saving < 0, "Upgrading from low to high costs more"

    def test_zero_context_tokens(self):
        cost = round_trip_switch_cost("high", "low", 0)
        assert cost == 0.0


class TestShuffledControl:
    def test_preserves_distribution(self):
        preds = np.array([0, 0, 0, 1, 1, 2, 3, 3, 3, 3])
        shuffled = shuffled_control(preds)
        assert sorted(shuffled) == sorted(preds)

    def test_changes_order(self):
        preds = np.array([0, 1, 2, 3, 0, 1, 2, 3, 0, 1])
        shuffled = shuffled_control(preds)
        assert not np.array_equal(preds, shuffled)
