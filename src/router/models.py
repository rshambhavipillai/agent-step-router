"""Logistic regression and LightGBM classifiers for tier routing.

Both classifiers use asymmetric class weights: higher tiers get more weight
to penalise under-provisioning (pred < gold) more than over-provisioning.
"""

from __future__ import annotations

from typing import Self

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

CLASS_WEIGHT = {0: 1, 1: 2, 2: 3, 3: 4}
# Class weights inflate the probability of high tiers. Policies that read
# probabilities, rather than the top class, should train without them.
EQUAL_WEIGHT = {0: 1, 1: 1, 2: 1, 3: 1}
N_TIERS = 4


def _all_tiers(proba: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """Widen probabilities to one column per tier; tiers unseen in training get 0."""
    full = np.zeros((len(proba), N_TIERS))
    full[:, np.asarray(classes, dtype=int)] = proba
    return full


class LogisticRouter:
    """Multinomial logistic regression with scaled features."""

    def __init__(self, class_weight: dict[int, int] | None = None) -> None:
        cw = class_weight or CLASS_WEIGHT
        self._pipe = Pipeline([
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    class_weight=cw,
                    solver="lbfgs",
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ])

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> Self:
        self._pipe.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self._pipe.predict(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return one probability per tier, shape (n_steps, 4)."""
        return _all_tiers(self._pipe.predict_proba(X), self._pipe.classes_)


class LGBMRouter:
    """LightGBM classifier with shallow trees (5 features, 970 rows)."""

    def __init__(self, class_weight: dict[int, int] | None = None) -> None:
        self._class_weight = class_weight or CLASS_WEIGHT

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> Self:
        from lightgbm import LGBMClassifier

        present = set(np.unique(y))
        cw = {k: v for k, v in self._class_weight.items() if k in present}
        self._model = LGBMClassifier(
            class_weight=cw,
            n_estimators=100,
            max_depth=4,
            num_leaves=15,
            random_state=42,
            verbose=-1,
        )
        self._model.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self._model.predict(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return one probability per tier, shape (n_steps, 4)."""
        return _all_tiers(self._model.predict_proba(X), self._model.classes_)
