"""Compare the careful router with the simple task-type rule.

The careful router picks the cheapest tier it is confident about, so a doubtful step
goes to a stronger model. The confidence level is chosen on training tasks only, by an
inner cross-validation: the cheapest level that passes at least as many training tasks
as the simple rule. Test tasks are never used for that choice.

Usage: python scripts/run_confidence.py
Writes results/confidence_table.csv, confidence_vs_rule.csv and confidence_levels.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.eval.baselines import random_tier, workload_only
from src.eval.data import (
    TIER_ID_TO_NAME,
    load_question_bank,
    trajectory_grouped_kfold,
    trajectory_key,
)
from src.router.cost import FALLBACK_OUTPUT_TOKENS, StepTokens, trajectory_cost
from src.router.features import extract_features
from src.router.models import EQUAL_WEIGHT, LGBMRouter, LogisticRouter
from src.router.policies import cheapest_confident_tier, shuffled_control

RESULTS_DIR = Path("results")
LEVELS = (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.925, 0.95, 0.96, 0.97, 0.98, 0.99, 0.995, 0.999)
SEEDS = (42, 43, 44, 45, 46)
N_BOOT = 2000
MODELS = {"logistic": LogisticRouter, "lgbm": LGBMRouter}
RULE = "workload_only"


def task_scores(df: pd.DataFrame, preds: np.ndarray) -> pd.DataFrame:
    """Return pass/fail and cache-aware cost for each task (trajectory)."""
    rows = {}
    steps = pd.DataFrame({
        "task": trajectory_key(df).to_numpy(), "pred": preds,
        "gold": df["target_tier_id"].to_numpy(), "tokens": df["prompt_tokens"].to_numpy(),
        "step": df["step_index"].to_numpy(),
    }).sort_values(["task", "step"])
    for task, g in steps.groupby("task", sort=False):
        tokens = [StepTokens(int(t), FALLBACK_OUTPUT_TOKENS) for t in g["tokens"]]
        _, cost = trajectory_cost([TIER_ID_TO_NAME[int(p)] for p in g["pred"]], tokens)
        rows[task] = {"passed": bool((g["pred"] >= g["gold"]).all()), "cost": cost}
    return pd.DataFrame.from_dict(rows, orient="index")


def choose_level(train: pd.DataFrame, features: pd.DataFrame, model_cls: type) -> float:
    """Pick the cheapest confidence level that matches the rule on training tasks."""
    proba = np.zeros((len(train), 4))
    rule = np.zeros(len(train), dtype=int)
    position = pd.Series(np.arange(len(train)), index=train.index)
    for fit, held_out in trajectory_grouped_kfold(train):
        model = model_cls(EQUAL_WEIGHT)
        model.fit(features.loc[fit.index], fit["target_tier_id"].to_numpy())
        rows = position.loc[held_out.index].to_numpy()
        proba[rows] = model.predict_proba(features.loc[held_out.index])
        rule[rows] = workload_only(held_out, train_df=fit)

    target = task_scores(train, rule)["passed"].mean()
    scored = []
    for level in LEVELS:
        s = task_scores(train, cheapest_confident_tier(proba, level))
        scored.append((s["passed"].mean(), s["cost"].sum(), level))
    good = [s for s in scored if s[0] >= target]
    if good:
        return min(good, key=lambda s: s[1])[2]
    return max(scored, key=lambda s: (s[0], -s[1]))[2]


def predict_all(
    df: pd.DataFrame, features: pd.DataFrame, seed: int
) -> tuple[dict[str, np.ndarray], list[dict]]:
    """Return test-fold predictions for every policy, plus the levels chosen."""
    preds: dict[str, np.ndarray] = {}
    levels = []
    position = pd.Series(np.arange(len(df)), index=df.index)

    for fold, (train, test) in enumerate(trajectory_grouped_kfold(df, seed=seed), start=1):
        rows = position.loc[test.index].to_numpy()
        y = train["target_tier_id"].to_numpy()
        fold_preds = {
            "always_high": np.full(len(test), 3), "always_low": np.zeros(len(test)),
            "random": random_tier(test, seed), RULE: workload_only(test, train_df=train),
            "oracle": test["target_tier_id"].to_numpy(),
        }
        for name, model_cls in MODELS.items():
            plain = model_cls().fit(features.loc[train.index], y)
            fold_preds[name] = plain.predict(features.loc[test.index])
            level = choose_level(train, features, model_cls)
            levels.append({"seed": seed, "fold": fold, "model": name, "level": level})
            careful = model_cls(EQUAL_WEIGHT).fit(features.loc[train.index], y)
            proba = careful.predict_proba(features.loc[test.index])
            fold_preds[f"{name}_careful"] = cheapest_confident_tier(proba, level)
            fold_preds[f"{name}_careful_shuffled"] = shuffled_control(
                fold_preds[f"{name}_careful"], seed
            )
        for name, p in fold_preds.items():
            preds.setdefault(name, np.zeros(len(df), dtype=int))[rows] = p
    return preds, levels


def bootstrap_vs_rule(passed: pd.DataFrame, cost: pd.DataFrame, name: str) -> dict:
    """Difference to the rule in percentage points, resampling whole tasks (paired)."""
    rng = np.random.default_rng(42)
    picks = rng.integers(0, len(passed), size=(N_BOOT, len(passed)))

    def differences(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p = passed.to_numpy()[rows].mean(axis=-2)
        c = cost.to_numpy()[rows].sum(axis=-2)
        policy, rule = passed.columns.get_loc(name), passed.columns.get_loc(RULE)
        high = passed.columns.get_loc("always_high")
        return (
            100 * (p[..., policy] - p[..., rule]),
            100 * (c[..., rule] - c[..., policy]) / c[..., high],
        )

    point = differences(np.arange(len(passed)))
    boot = differences(picks)
    out: dict = {"policy": name}
    for label, value, samples in zip(("passed", "saved"), point, boot, strict=True):
        low, high = np.percentile(samples, [2.5, 97.5])
        out |= {f"{label}_diff": value, f"{label}_low": low, f"{label}_high": high}
    return out


def run(df: pd.DataFrame, seeds: tuple[int, ...] = SEEDS) -> dict[str, pd.DataFrame]:
    """Repeat the 5-fold comparison for each seed and average the results per task."""
    df = df.reset_index(drop=True)
    df["prompt_tokens"] = [len(str(m)) // 4 for m in df["messages"]]
    features = extract_features(df)
    passed, cost, levels = [], [], []
    for seed in seeds:
        preds, chosen = predict_all(df, features, seed)
        scores = {name: task_scores(df, p) for name, p in preds.items()}
        passed.append(pd.DataFrame({n: s["passed"].astype(float) for n, s in scores.items()}))
        cost.append(pd.DataFrame({n: s["cost"] for n, s in scores.items()}))
        levels += chosen
        print(f"  Seed {seed} done")

    mean_passed, mean_cost = sum(passed) / len(seeds), sum(cost) / len(seeds)
    swe = mean_passed.index.str.startswith("swebench||")
    tables, diffs = [], []
    for subset, mask in {"all": swe | True, "swebench": swe, "non_swebench": ~swe}.items():
        if not mask.any():
            continue
        p, c = mean_passed[mask], mean_cost[mask]
        by_seed = pd.DataFrame([100 * s[mask].mean() for s in passed])
        tables.append(pd.DataFrame({
            "subset": subset, "policy": p.columns, "tasks_passed_%": 100 * p.mean().to_numpy(),
            "tasks_passed_min_%": by_seed.min().to_numpy(),
            "tasks_passed_max_%": by_seed.max().to_numpy(),
            "cost_usd": c.sum().to_numpy(),
            "cost_saved_%": 100 * (1 - c.sum() / c["always_high"].sum()).to_numpy(),
        }))
        diffs += [
            {"subset": subset, **bootstrap_vs_rule(p, c, name)}
            for name in p.columns if name.startswith(tuple(MODELS))
        ]
    return {
        "confidence_table": pd.concat(tables), "confidence_vs_rule": pd.DataFrame(diffs),
        "confidence_levels": pd.DataFrame(levels),
    }


def readme_section() -> list[str]:
    """README lines for this comparison, read from the saved tables."""
    table = pd.read_csv(RESULTS_DIR / "confidence_table.csv")
    diffs = pd.read_csv(RESULTS_DIR / "confidence_vs_rule.csv").set_index(["subset", "policy"])
    passed = table.set_index(["subset", "policy"])["tasks_passed_%"]
    names = {
        RULE: "Simple rule (told the task type)", "lgbm": "First router",
        "lgbm_careful": "**Careful router**", "lgbm_careful_shuffled": "Careful, shuffled control",
        "logistic": "Logistic router", "logistic_careful": "Careful logistic router",
    }
    lines = [
        "### Making the router more careful",
        "",
        "One step sent to a model that is too weak fails the whole task. The first router did this",
        "often on coding tasks. The careful router picks the cheapest tier it is confident about,",
        "so a doubtful step goes to a stronger model. The confidence level is chosen on training",
        "tasks only.",
        "",
        "| Policy | Tasks passed | Cost saved | Passed vs rule (points) | Saved vs rule (points) |",
        "|---|---|---|---|---|",
    ]
    for name, label in names.items():
        row = table[(table["subset"] == "all") & (table["policy"] == name)].iloc[0]
        cells = ["\u2014", "\u2014"]
        if name != RULE:
            d = diffs.loc[("all", name)]
            cells = [
                f"{d[f'{k}_diff']:+.1f} [{d[f'{k}_low']:+.1f}, {d[f'{k}_high']:+.1f}]"
                for k in ("passed", "saved")
            ]
        lines.append(
            f"| {label} | {row['tasks_passed_%']:.1f}% | {row['cost_saved_%']:.1f}% "
            f"| {cells[0]} | {cells[1]} |"
        )
    return [
        *lines,
        "",
        f"On coding tasks (SWE-bench) the pass rate rose from {passed['swebench', 'lgbm']:.1f}% to "
        f"{passed['swebench', 'lgbm_careful']:.1f}%.",
        "Overall the careful LightGBM router and the rule are within the margin of error on both",
        "measures. The rule is told the task type; the router only reads the messages.",
        "",
        "5-fold cross-validation repeated with five random splits, so the first router's numbers",
        "differ slightly from the single-split table below. Brackets are 95% intervals from",
        "resampling whole tasks. Reproduce with `python scripts/run_confidence.py`.",
        "",
    ]


def main() -> None:
    tables = run(load_question_bank())
    for name, table in tables.items():
        table.round(3).to_csv(RESULTS_DIR / f"{name}.csv", index=False)
        if name != "confidence_levels":
            print(f"\n{name}\n{table.round(1).to_string(index=False)}")
    print(f"\nSaved to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
