"""Router policies: trained model wrapper, shuffled control, switching-aware filter.

RouterPolicy wraps a trained classifier and feature extraction into one predict call.
ShuffledControl breaks the step-prediction correspondence to prove the router
actually reads each step (RouteMatrix finding from CLAUDE.md).
cheapest_confident_tier moves a step to a stronger tier when the model is unsure.
SwitchingAwarePolicy suppresses tier switches that cost more than they save.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.eval.data import TIER_ID_TO_NAME, trajectory_key
from src.router.cost import per_step_saving, round_trip_switch_cost
from src.router.features import extract_features


class RouterPolicy:
    """Extract features and predict tier_ids using a trained model."""

    def __init__(self, model: object) -> None:
        self._model = model

    def fit(self, df: pd.DataFrame) -> None:
        X = extract_features(df)
        y = df["target_tier_id"].values
        self._model.fit(X, y)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = extract_features(df)
        return self._model.predict(X)


def cheapest_confident_tier(proba: np.ndarray, confidence: float) -> np.ndarray:
    """Pick the cheapest tier that is strong enough with at least this confidence.

    A tier is strong enough when the needed tier is not above it, so its chance is
    P(needed tier <= tier). A doubtful step moves up; ``high`` always qualifies.
    """
    strong_enough = np.cumsum(proba, axis=1) >= confidence
    strong_enough[:, -1] = True
    return strong_enough.argmax(axis=1)


def shuffled_control(
    predictions: np.ndarray,
    seed: int = 42,
) -> np.ndarray:
    """Shuffle predictions across steps, preserving the distribution.

    If the shuffled version scores nearly as well as the original, the router
    isn't really reading each step — it's just matching the tier distribution.
    """
    rng = np.random.default_rng(seed)
    shuffled = predictions.copy()
    rng.shuffle(shuffled)
    return shuffled


class SwitchingAwarePolicy:
    """Filter router predictions: switch only when the h-step saving exceeds switch cost.

    Upgrades (to a stronger tier) are always allowed — under-provisioning fails the step.
    Downgrades (to a cheaper tier) are allowed only when ``h * per_step_saving >
    round_trip_switch_cost``.
    """

    def __init__(self, h: int = 3, context_tokens: int | None = None) -> None:
        self.h = h
        self.context_tokens = context_tokens

    def apply(
        self,
        base_predictions: np.ndarray,
        df: pd.DataFrame,
    ) -> np.ndarray:
        """Filter base_predictions, suppressing switches that don't pay off."""
        result = base_predictions.copy()
        traj_keys = trajectory_key(df).values
        current_tier_id = int(result[0])

        for i in range(1, len(result)):
            if traj_keys[i] != traj_keys[i - 1]:
                current_tier_id = int(base_predictions[i])
                continue

            proposed = int(base_predictions[i])
            if proposed == current_tier_id:
                continue

            if proposed > current_tier_id:
                current_tier_id = proposed
                continue

            ctx = self._context_tokens_for_step(df, i)
            curr_name = TIER_ID_TO_NAME[current_tier_id]
            prop_name = TIER_ID_TO_NAME[proposed]

            saving = per_step_saving(curr_name, prop_name, ctx)
            switch_cost = round_trip_switch_cost(curr_name, prop_name, ctx)

            if self.h * saving > switch_cost:
                current_tier_id = proposed
            else:
                result[i] = current_tier_id

        return result

    def _context_tokens_for_step(self, df: pd.DataFrame, i: int) -> int:
        if self.context_tokens is not None:
            return self.context_tokens
        msgs = df.iloc[i]["messages"]
        return len(str(msgs)) // 4
