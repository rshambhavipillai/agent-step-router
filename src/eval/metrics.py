"""Routing evaluation metrics.

Higher tier_id = stronger model (low=0, mid=1, mid_high=2, high=3).
A step passes when pred_tier_id >= gold_tier_id (never under-provisions).
A trajectory passes only when ALL its steps pass.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.eval.data import trajectory_key


def step_pass_rate(pred: np.ndarray, gold: np.ndarray) -> float:
    """Fraction of steps where pred_tier_id >= gold_tier_id."""
    pred, gold = np.asarray(pred), np.asarray(gold)
    if len(pred) != len(gold):
        raise ValueError("pred and gold must have the same length")
    if len(pred) == 0:
        return float("nan")
    return float(np.mean(pred >= gold))


def trajectory_pass_rate(df: pd.DataFrame) -> float:
    """Fraction of trajectories where every step passes.

    Expects columns: benchmark, instance_id, pred_tier_id, target_tier_id.
    """
    keys = trajectory_key(df)
    step_pass = df["pred_tier_id"] >= df["target_tier_id"]
    traj_pass = step_pass.groupby(keys).all()
    if len(traj_pass) == 0:
        return float("nan")
    return float(traj_pass.mean())


def exact_match_rate(pred: np.ndarray, gold: np.ndarray) -> float:
    """Fraction of steps where pred_tier_id == gold_tier_id."""
    pred, gold = np.asarray(pred), np.asarray(gold)
    if len(pred) != len(gold):
        raise ValueError("pred and gold must have the same length")
    if len(pred) == 0:
        return float("nan")
    return float(np.mean(pred == gold))


def cost_savings_percent(
    baseline_cost: float,
    router_cost: float,
    oracle_cost: float,
) -> float:
    """100 * (baseline - router) / (baseline - oracle).

    Returns NaN when the denominator is zero (no headroom).
    """
    denom = baseline_cost - oracle_cost
    if denom <= 0:
        return float("nan")
    return 100.0 * (baseline_cost - router_cost) / denom


def under_provision_rate(pred: np.ndarray, gold: np.ndarray) -> float:
    """Fraction of steps where pred < gold (model too weak)."""
    pred, gold = np.asarray(pred), np.asarray(gold)
    return float(np.mean(pred < gold))


def over_provision_rate(pred: np.ndarray, gold: np.ndarray) -> float:
    """Fraction of steps where pred > gold (model stronger than needed)."""
    pred, gold = np.asarray(pred), np.asarray(gold)
    return float(np.mean(pred > gold))
