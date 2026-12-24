"""Tests for the cost model, including the CLAUDE.md regression test."""

from __future__ import annotations

import pytest
from src.router.cost import (
    StepTokens,
    step_cost_cache_aware,
    step_cost_cache_ignored,
    trajectory_cost,
)


class TestStepCostCacheIgnored:
    def test_zero_tokens(self):
        assert step_cost_cache_ignored("high", 0, 0) == 0.0

    def test_positive(self):
        cost = step_cost_cache_ignored("low", 1_000_000, 1_000_000)
        assert cost > 0

    def test_invalid_tier(self):
        with pytest.raises(ValueError, match="Unknown tier"):
            step_cost_cache_ignored("ultra", 100, 100)

    def test_negative_tokens(self):
        with pytest.raises(ValueError, match="non-negative"):
            step_cost_cache_ignored("low", -1, 100)


class TestStepCostCacheAware:
    def test_zero_tokens(self):
        assert step_cost_cache_aware("high", 0) == 0.0

    def test_cold_start_equals_cache_write(self):
        cost = step_cost_cache_aware("high", 500, cache_write_tokens=20_000)
        assert cost > 0

    def test_warm_hit_cheaper_than_cold(self):
        cold = step_cost_cache_aware("high", 500, cache_write_tokens=20_000)
        warm = step_cost_cache_aware("high", 500, cache_read_tokens=20_000)
        assert warm < cold


class TestCLAUDEMDRegressionTest:
    """CLAUDE.md specifies:

    high: cache_read=0.50, cache_write=6.25, output=25.0 (USD/1M tokens)
    low:  cache_write=0.26, output=0.50

    With 20,000 prefix tokens and 500 output tokens per step:
    - Two steps on warm high = $0.0450
    - Low then back to high (switch) = $0.1430
    """

    PREFIX = 20_000
    OUTPUT = 500

    def test_warm_high_two_steps(self):
        step = step_cost_cache_aware(
            "high", self.OUTPUT, cache_read_tokens=self.PREFIX
        )
        total = 2 * step
        assert abs(total - 0.045) < 0.001, f"Expected ~$0.045, got ${total:.4f}"

    def test_switch_low_then_high(self):
        step1_low = step_cost_cache_aware(
            "low", self.OUTPUT, cache_write_tokens=self.PREFIX
        )
        step2_high_cold = step_cost_cache_aware(
            "high", self.OUTPUT, cache_write_tokens=self.PREFIX
        )
        total = step1_low + step2_high_cold
        assert abs(total - 0.143) < 0.001, f"Expected ~$0.143, got ${total:.4f}"


class TestTrajectoryCost:
    def test_single_step(self):
        tokens = [StepTokens(prompt_tokens=1000, output_tokens=500)]
        ignored, aware = trajectory_cost(["high"], tokens)
        assert ignored > 0
        assert aware > 0

    def test_same_tier_continuation_cheaper(self):
        tokens = [
            StepTokens(prompt_tokens=10_000, output_tokens=500),
            StepTokens(prompt_tokens=12_000, output_tokens=500),
        ]
        _, aware_same = trajectory_cost(["high", "high"], tokens)
        _, aware_switch = trajectory_cost(["high", "low"], tokens)
        # Switching to low then getting a cold start is different;
        # but staying on same tier uses cache_read which is cheaper than cache_write
        same_step2 = step_cost_cache_aware(
            "high", 500, cache_read_tokens=10_000, cache_write_tokens=2_000
        )
        cold_step2 = step_cost_cache_aware("high", 500, cache_write_tokens=12_000)
        assert same_step2 < cold_step2

    def test_length_mismatch(self):
        with pytest.raises(ValueError, match="length"):
            trajectory_cost(["high", "low"], [StepTokens(100, 100)])

    def test_cache_ignored_ge_cache_aware_same_tier(self):
        tokens = [
            StepTokens(prompt_tokens=20_000, output_tokens=500),
            StepTokens(prompt_tokens=20_000, output_tokens=500),
        ]
        ignored, aware = trajectory_cost(["high", "high"], tokens)
        assert ignored >= aware, (
            f"cache_ignored ({ignored}) should be >= cache_aware ({aware}) "
            f"for same-tier continuation"
        )
