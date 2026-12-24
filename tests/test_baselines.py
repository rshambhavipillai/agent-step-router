"""Tests for baseline routing policies."""

from __future__ import annotations

import numpy as np
import pytest
from src.eval.baselines import (
    always_high,
    always_low,
    best_single_tier,
    oracle,
    random_tier,
    workload_only,
)
from src.eval.data import load_question_bank, trajectory_grouped_split
from src.eval.metrics import exact_match_rate, step_pass_rate, trajectory_pass_rate


@pytest.fixture(scope="module")
def df():
    return load_question_bank()


@pytest.fixture(scope="module")
def train_test(df):
    return trajectory_grouped_split(df)


class TestAlwaysHigh:
    def test_shape(self, df):
        preds = always_high(df)
        assert len(preds) == len(df)

    def test_step_pass_rate_is_1(self, df):
        preds = always_high(df)
        gold = df["target_tier_id"].values
        assert step_pass_rate(preds, gold) == 1.0

    def test_trajectory_pass_rate_is_1(self, df):
        preds = always_high(df)
        df_eval = df.copy()
        df_eval["pred_tier_id"] = preds
        assert trajectory_pass_rate(df_eval) == 1.0


class TestAlwaysLow:
    def test_shape(self, df):
        preds = always_low(df)
        assert len(preds) == len(df)
        assert (preds == 0).all()


class TestOracle:
    def test_exact_match_is_1(self, df):
        preds = oracle(df)
        gold = df["target_tier_id"].values
        assert exact_match_rate(preds, gold) == 1.0

    def test_step_pass_rate_is_1(self, df):
        preds = oracle(df)
        gold = df["target_tier_id"].values
        assert step_pass_rate(preds, gold) == 1.0


class TestRandom:
    def test_shape(self, df):
        preds = random_tier(df)
        assert len(preds) == len(df)

    def test_deterministic(self, df):
        p1 = random_tier(df, seed=123)
        p2 = random_tier(df, seed=123)
        assert np.array_equal(p1, p2)

    def test_all_tiers_present(self, df):
        preds = random_tier(df)
        assert set(preds) == {0, 1, 2, 3}


class TestWorkloadOnly:
    def test_shape(self, df, train_test):
        train, test = train_test
        preds = workload_only(test, train_df=train)
        assert len(preds) == len(test)

    def test_beats_always_low(self, df, train_test):
        """The workload shortcut should score better than always_low."""
        train, test = train_test
        gold = test["target_tier_id"].values
        wl_preds = workload_only(test, train_df=train)
        low_preds = always_low(test)
        assert step_pass_rate(wl_preds, gold) >= step_pass_rate(low_preds, gold)


class TestBestSingleTier:
    def test_returns_one_tier(self, df, train_test):
        train, test = train_test
        preds = best_single_tier(test, train_df=train)
        assert len(set(preds)) == 1
