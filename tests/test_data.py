"""Tests for the data loader and split logic."""

from __future__ import annotations

import pytest
from src.eval.data import (
    TIER_NAME_TO_ID,
    load_question_bank,
    trajectory_grouped_kfold,
    trajectory_grouped_split,
    trajectory_key,
)


@pytest.fixture(scope="module")
def df():
    return load_question_bank()


def test_shape(df):
    assert len(df) == 970


def test_columns(df):
    expected = {
        "id", "benchmark", "scenario", "instance_id", "step_index",
        "total_steps", "target_tier", "target_tier_id", "messages", "functions",
    }
    assert set(df.columns) == expected


def test_tier_consistency(df):
    for _, row in df.iterrows():
        assert TIER_NAME_TO_ID[row["target_tier"]] == row["target_tier_id"]


def test_tier_id_values(df):
    assert set(df["target_tier_id"].unique()) == {0, 1, 2, 3}


def test_step_index_valid(df):
    assert (df["step_index"] <= df["total_steps"]).all()


def test_trajectory_count(df):
    keys = trajectory_key(df)
    assert keys.nunique() == 520


def test_benchmark_counts(df):
    counts = df["benchmark"].value_counts().to_dict()
    assert counts["swebench"] == 336
    assert counts["bfcl"] == 248
    assert counts["mtrag"] == 193
    assert counts["qmsum"] == 145
    assert counts["pinchbench"] == 48


def test_tier_counts(df):
    counts = df["target_tier_id"].value_counts().to_dict()
    assert counts[0] == 689
    assert counts[1] == 62
    assert counts[2] == 49
    assert counts[3] == 170


def test_grouped_split_no_leakage(df):
    train, test = trajectory_grouped_split(df)
    train_keys = set(trajectory_key(train))
    test_keys = set(trajectory_key(test))
    assert train_keys.isdisjoint(test_keys), "Trajectory leaked between train and test"


def test_grouped_split_covers_all_rows(df):
    train, test = trajectory_grouped_split(df)
    assert len(train) + len(test) == len(df)


def test_grouped_kfold_no_leakage(df):
    for train, test in trajectory_grouped_kfold(df, n_splits=3):
        train_keys = set(trajectory_key(train))
        test_keys = set(trajectory_key(test))
        assert train_keys.isdisjoint(test_keys)


def test_grouped_kfold_workloads_in_both(df):
    for train, test in trajectory_grouped_kfold(df, n_splits=3):
        train_wl = set(train["benchmark"])
        test_wl = set(test["benchmark"])
        assert len(test_wl) > 0
        assert len(train_wl) > 0
