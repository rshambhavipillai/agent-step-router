"""Tests for the careful router and its comparison with the simple rule."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scripts.run_confidence import LEVELS, choose_level, run, task_scores
from src.router.models import EQUAL_WEIGHT, LGBMRouter, LogisticRouter
from src.router.policies import cheapest_confident_tier


class TestCheapestConfidentTier:
    def test_doubtful_step_moves_to_a_stronger_tier(self) -> None:
        proba = np.array([[0.7, 0.2, 0.05, 0.05]])
        assert cheapest_confident_tier(proba, 0.6)[0] == 0
        assert cheapest_confident_tier(proba, 0.85)[0] == 1
        assert cheapest_confident_tier(proba, 0.99)[0] == 3

    def test_more_confidence_never_picks_a_weaker_tier(self) -> None:
        proba = np.random.default_rng(0).dirichlet(np.ones(4), size=200)
        picks = [cheapest_confident_tier(proba, level) for level in LEVELS]
        assert all((b >= a).all() for a, b in zip(picks, picks[1:], strict=False))

    def test_high_is_used_when_rounding_keeps_the_sum_below_one(self) -> None:
        assert cheapest_confident_tier(np.array([[0.1, 0.1, 0.1, 0.6]]), 0.99)[0] == 3


@pytest.mark.parametrize("model_cls", [LogisticRouter, LGBMRouter])
def test_predict_proba_has_a_column_for_unseen_tiers(model_cls: type) -> None:
    X = pd.DataFrame({"a": np.arange(60.0)})
    y = np.where(X["a"] < 30, 0, 3)
    proba = model_cls(EQUAL_WEIGHT).fit(X, y).predict_proba(X)
    assert proba.shape == (60, 4)
    assert (proba[:, 1:3] == 0).all()
    assert np.allclose(proba.sum(axis=1), 1)


def _bank(n_tasks: int = 30) -> pd.DataFrame:
    """Easy chat tasks and hard coding tasks, two steps each."""
    rows = []
    for i in range(n_tasks):
        hard = i % 2 == 0
        for step in (1, 2):
            text = "fix the bug in this code " * 40 if hard else "hello"
            rows.append({
                "benchmark": "swebench" if hard else "bfcl", "instance_id": f"t{i}",
                "step_index": step, "target_tier_id": 3 if hard else 0,
                "messages": [{"role": "user", "content": text}], "functions": None,
            })
    return pd.DataFrame(rows)


def test_a_task_fails_if_one_step_is_too_weak() -> None:
    df = _bank(2).assign(prompt_tokens=100)
    scores = task_scores(df, np.array([3, 0, 0, 0]))
    assert scores["passed"].to_dict() == {"swebench||t0": False, "bfcl||t1": True}
    assert (scores["cost"] > 0).all()


def test_level_is_chosen_from_the_training_tasks_it_is_given() -> None:
    df = _bank().assign(prompt_tokens=100)
    features = pd.DataFrame({"length": [len(m[0]["content"]) for m in df["messages"]]})
    assert choose_level(df, features, LogisticRouter) in LEVELS


def test_run_reports_every_policy_and_ranks_the_oracle_first() -> None:
    tables = run(_bank(), seeds=(1,))
    table = tables["confidence_table"].set_index(["subset", "policy"])
    assert table.loc[("all", "oracle"), "tasks_passed_%"] == 100
    assert table.loc[("all", "always_high"), "cost_saved_%"] == 0
    assert {"lgbm_careful", "logistic_careful"} <= set(tables["confidence_vs_rule"]["policy"])
