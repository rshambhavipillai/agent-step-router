"""Six baseline routing policies.

Each function takes a DataFrame (with the question bank schema) and returns
an array of predicted tier_ids (int, 0-3).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def always_high(df: pd.DataFrame) -> np.ndarray:
    """Predict the strongest tier for every step. Never under-provisions."""
    return np.full(len(df), 3, dtype=int)


def always_low(df: pd.DataFrame) -> np.ndarray:
    """Predict the cheapest tier for every step. Minimum cost."""
    return np.full(len(df), 0, dtype=int)


def best_single_tier(
    df: pd.DataFrame,
    train_df: pd.DataFrame | None = None,
) -> np.ndarray:
    """Predict whichever single tier maximises trajectory pass rate on train_df.

    If train_df is None, uses df itself (for oracle-style comparison only).
    """
    ref = train_df if train_df is not None else df
    gold = ref["target_tier_id"].values

    best_tier = 3
    best_pass = -1.0
    for tier_id in range(4):
        preds = np.full(len(ref), tier_id, dtype=int)
        pass_rate = float(np.mean(preds >= gold))
        if pass_rate > best_pass or (pass_rate == best_pass and tier_id < best_tier):
            best_pass = pass_rate
            best_tier = tier_id

    return np.full(len(df), best_tier, dtype=int)


def random_tier(df: pd.DataFrame, seed: int = 42) -> np.ndarray:
    """Uniform random tier for each step."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, 4, size=len(df))


def workload_only(
    df: pd.DataFrame,
    train_df: pd.DataFrame | None = None,
) -> np.ndarray:
    """Predict the majority tier per workload (benchmark field).

    Exposes the "workload shortcut" — if this scores well, any router must
    beat it to be useful.
    """
    ref = train_df if train_df is not None else df
    majority = ref.groupby("benchmark")["target_tier_id"].agg(lambda x: x.mode().iloc[0])
    return df["benchmark"].map(majority).astype(int).values


def oracle(df: pd.DataFrame) -> np.ndarray:
    """Predict exactly the gold tier_id. Upper bound."""
    return df["target_tier_id"].values.copy()


BASELINES: dict[str, callable] = {
    "always_high": always_high,
    "always_low": always_low,
    "best_single_tier": best_single_tier,
    "random": random_tier,
    "workload_only": workload_only,
    "oracle": oracle,
}
