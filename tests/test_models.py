"""Tests for src/router/models.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
from src.router.features import FEATURE_NAMES
from src.router.models import CLASS_WEIGHT, LGBMRouter, LogisticRouter


def _make_features(n: int = 100, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = {
        "context_size": rng.uniform(5, 12, n),
        "tool_call_count": rng.integers(0, 10, n).astype(float),
        "reasoning_depth": rng.integers(0, 20, n).astype(float),
        "output_format": rng.integers(0, 2, n).astype(float),
        "step_position": rng.uniform(0.1, 1.0, n),
    }
    return pd.DataFrame(data, columns=FEATURE_NAMES)


def _make_labels(n: int = 100, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 4, n)


class TestLogisticRouter:
    def test_predict_valid_tiers(self):
        X = _make_features(100)
        y = _make_labels(100)
        model = LogisticRouter()
        model.fit(X, y)
        preds = model.predict(X)
        assert set(preds).issubset({0, 1, 2, 3})

    def test_predict_shape(self):
        X_train = _make_features(100)
        y_train = _make_labels(100)
        X_test = _make_features(20, seed=99)
        model = LogisticRouter()
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        assert len(preds) == 20

    def test_asymmetric_weight_upward_bias(self):
        """With mostly-high labels, asymmetric weights push predictions up."""
        rng = np.random.default_rng(42)
        X = _make_features(200)
        y = np.full(200, 3)
        y[:20] = rng.integers(0, 3, 20)
        model = LogisticRouter()
        model.fit(X, y)
        preds = model.predict(X)
        assert np.mean(preds >= 2) > 0.8


class TestLGBMRouter:
    def test_predict_valid_tiers(self):
        X = _make_features(100)
        y = _make_labels(100)
        model = LGBMRouter()
        model.fit(X, y)
        preds = model.predict(X)
        assert set(preds).issubset({0, 1, 2, 3})

    def test_predict_shape(self):
        X_train = _make_features(100)
        y_train = _make_labels(100)
        X_test = _make_features(20, seed=99)
        model = LGBMRouter()
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        assert len(preds) == 20

    def test_asymmetric_weight_upward_bias(self):
        """With mostly-high labels, asymmetric weights push predictions up."""
        rng = np.random.default_rng(42)
        X = _make_features(200)
        y = np.full(200, 3)
        y[:20] = rng.integers(0, 3, 20)
        model = LGBMRouter()
        model.fit(X, y)
        preds = model.predict(X)
        assert np.mean(preds >= 2) > 0.8

    def test_class_weight_dict(self):
        assert CLASS_WEIGHT == {0: 1, 1: 2, 2: 3, 3: 4}
