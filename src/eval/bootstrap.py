"""Trajectory-resampled bootstrap confidence intervals.

Resamples by trajectory (not by row) per CLAUDE.md trap #3.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from src.eval.data import trajectory_key


def bootstrap_metric(
    df: pd.DataFrame,
    metric_fn: Callable[[pd.DataFrame], float],
    n_boot: int = 2000,
    seed: int = 42,
    ci: float = 0.95,
) -> tuple[float, float, float]:
    """Compute (point_estimate, ci_low, ci_high) via trajectory bootstrap.

    Parameters
    ----------
    df : DataFrame with pred_tier_id, target_tier_id, benchmark, instance_id columns.
    metric_fn : Takes a DataFrame and returns a scalar metric.
    n_boot : Number of bootstrap resamples.
    seed : Random seed for reproducibility.
    ci : Confidence level (default 0.95 for 95% CI).

    Returns
    -------
    (point, lo, hi) where point is metric_fn(df) and lo/hi are percentile bounds.
    """
    point = metric_fn(df)

    keys = trajectory_key(df)
    unique_keys = keys.unique()
    n_traj = len(unique_keys)

    key_to_rows: dict[str, list[int]] = {}
    for idx, k in zip(df.index, keys):
        key_to_rows.setdefault(k, []).append(idx)

    rng = np.random.default_rng(seed)
    boot_values = np.empty(n_boot)

    for b in range(n_boot):
        sampled_keys = rng.choice(unique_keys, size=n_traj, replace=True)
        row_indices = []
        for k in sampled_keys:
            row_indices.extend(key_to_rows[k])
        boot_df = df.loc[row_indices].copy()
        boot_df = boot_df.reset_index(drop=True)
        boot_values[b] = metric_fn(boot_df)

    alpha = (1.0 - ci) / 2.0
    lo = float(np.percentile(boot_values, 100 * alpha))
    hi = float(np.percentile(boot_values, 100 * (1 - alpha)))

    return point, lo, hi
