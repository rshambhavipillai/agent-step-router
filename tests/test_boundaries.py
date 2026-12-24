"""Tests that trajectory boundaries correctly reset cache and switching state."""

from __future__ import annotations

import numpy as np
import pandas as pd
from src.eval.data import TIER_ID_TO_NAME
from src.router.cost import FALLBACK_OUTPUT_TOKENS, step_cost_cache_aware
from src.router.policies import SwitchingAwarePolicy


def _make_two_trajectory_df() -> pd.DataFrame:
    """Two trajectories: A (2 steps, high→high) and B (2 steps, low→low)."""
    rows = [
        {
            "benchmark": "wl_a",
            "instance_id": "inst_1",
            "step_index": 1,
            "total_steps": 2,
            "target_tier": "high",
            "target_tier_id": 3,
            "messages": [{"role": "user", "content": "x" * 400}],
            "functions": None,
        },
        {
            "benchmark": "wl_a",
            "instance_id": "inst_1",
            "step_index": 2,
            "total_steps": 2,
            "target_tier": "high",
            "target_tier_id": 3,
            "messages": [{"role": "user", "content": "x" * 800}],
            "functions": None,
        },
        {
            "benchmark": "wl_b",
            "instance_id": "inst_2",
            "step_index": 1,
            "total_steps": 2,
            "target_tier": "low",
            "target_tier_id": 0,
            "messages": [{"role": "user", "content": "y" * 600}],
            "functions": None,
        },
        {
            "benchmark": "wl_b",
            "instance_id": "inst_2",
            "step_index": 2,
            "total_steps": 2,
            "target_tier": "low",
            "target_tier_id": 0,
            "messages": [{"role": "user", "content": "y" * 1000}],
            "functions": None,
        },
    ]
    return pd.DataFrame(rows)


def _cache_aware_cost_one_trajectory(
    df: pd.DataFrame, tier_ids: np.ndarray
) -> float:
    """Compute cache-aware cost for a single trajectory (no boundary issues)."""
    total = 0.0
    prev_tier: str | None = None
    prev_prompt_tokens = 0

    for i, tier_id in enumerate(tier_ids):
        tier = TIER_ID_TO_NAME[int(tier_id)]
        prompt_tokens = len(str(df.iloc[i]["messages"])) // 4

        if prev_tier is None or tier != prev_tier:
            total += step_cost_cache_aware(
                tier, FALLBACK_OUTPUT_TOKENS, cache_write_tokens=prompt_tokens
            )
        else:
            cache_read = min(prev_prompt_tokens, prompt_tokens)
            cache_write = max(prompt_tokens - prev_prompt_tokens, 0)
            total += step_cost_cache_aware(
                tier,
                FALLBACK_OUTPUT_TOKENS,
                cache_read_tokens=cache_read,
                cache_write_tokens=cache_write,
            )
        prev_tier = tier
        prev_prompt_tokens = prompt_tokens

    return total


class TestCacheAwareBoundary:
    def test_cache_aware_resets_at_trajectory_boundary(self):
        """Cost of two concatenated trajectories == sum of independent costs."""
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from scripts.run_static import _total_cost_cache_aware

        df = _make_two_trajectory_df()
        tier_ids = np.array([3, 3, 0, 0])

        combined_cost = _total_cost_cache_aware(df, tier_ids)

        traj_a = df.iloc[:2].copy()
        traj_b = df.iloc[2:].reset_index(drop=True).copy()
        cost_a = _cache_aware_cost_one_trajectory(traj_a, np.array([3, 3]))
        cost_b = _cache_aware_cost_one_trajectory(traj_b, np.array([0, 0]))

        assert abs(combined_cost - (cost_a + cost_b)) < 1e-10

    def test_no_cache_leak_across_trajectories(self):
        """Second trajectory's first step must be cold (cache_write), not warm."""
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from scripts.run_static import _total_cost_cache_aware

        df = _make_two_trajectory_df()
        all_high = np.array([3, 3, 3, 3])
        combined = _total_cost_cache_aware(df, all_high)

        single_traj = df.copy()
        single_traj["benchmark"] = "same"
        single_traj["instance_id"] = "same"
        single_as_one = _total_cost_cache_aware(single_traj, all_high)

        assert combined > single_as_one


class TestSwitchingPolicyBoundary:
    def test_switching_policy_resets_at_trajectory_boundary(self):
        """Second trajectory's tier is not filtered by first trajectory's last tier."""
        df = _make_two_trajectory_df()
        preds = np.array([3, 3, 0, 0])

        policy = SwitchingAwarePolicy(h=1)
        result = policy.apply(preds, df)

        assert result[2] == 0, (
            "Second trajectory's first step should use its own prediction (0), "
            f"not carry over tier 3 from previous trajectory. Got {result[2]}"
        )
        assert result[3] == 0

    def test_switching_policy_independent_trajectories(self):
        """Results match when trajectories are processed independently."""
        df = _make_two_trajectory_df()
        preds = np.array([3, 0, 0, 3])

        policy = SwitchingAwarePolicy(h=1)
        combined = policy.apply(preds, df)

        traj_a = df.iloc[:2].copy()
        result_a = policy.apply(np.array([3, 0]), traj_a)

        traj_b = df.iloc[2:].reset_index(drop=True).copy()
        result_b = policy.apply(np.array([0, 3]), traj_b)

        np.testing.assert_array_equal(combined[:2], result_a)
        np.testing.assert_array_equal(combined[2:], result_b)
