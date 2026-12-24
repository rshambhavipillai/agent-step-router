"""Load and split the TwinRouterBench question bank.

Default path is ``./TwinRouterBench`` relative to the working directory,
overridden by the ``TWINROUTERBENCH_ROOT`` environment variable.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

TIER_ID_TO_NAME: dict[int, str] = {0: "low", 1: "mid", 2: "mid_high", 3: "high"}
TIER_NAME_TO_ID: dict[str, int] = {v: k for k, v in TIER_ID_TO_NAME.items()}
VALID_TIER_IDS = frozenset(TIER_ID_TO_NAME.keys())

_KEEP_COLUMNS = [
    "id",
    "benchmark",
    "scenario",
    "instance_id",
    "step_index",
    "total_steps",
    "target_tier",
    "target_tier_id",
    "messages",
    "functions",
]


def _default_root() -> Path:
    env = os.environ.get("TWINROUTERBENCH_ROOT")
    if env:
        return Path(env)
    return Path("TwinRouterBench")


def _question_bank_path(root: Path | None = None) -> Path:
    r = root or _default_root()
    return r / "data" / "static" / "question_bank.jsonl"


def load_question_bank(root: Path | str | None = None) -> pd.DataFrame:
    """Load and validate the question bank, returning a DataFrame.

    Only columns relevant to routing are kept. Metadata fields like notes,
    collector, collected_at, benchmark_version and pipeline_stage are excluded
    to prevent accidental use as features.
    """
    path = _question_bank_path(Path(root) if root else None)
    if not path.is_file():
        raise FileNotFoundError(
            f"Question bank not found at {path}. Set TWINROUTERBENCH_ROOT or "
            f"pass root= pointing to the TwinRouterBench repo."
        )

    rows: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            rows.append({k: record.get(k) for k in _KEEP_COLUMNS})

    df = pd.DataFrame(rows)
    _validate(df)
    return df


def _validate(df: pd.DataFrame) -> None:
    """Check invariants from the manifest and CLAUDE.md."""
    if len(df) == 0:
        raise ValueError("Question bank is empty")

    bad_tiers = set(df["target_tier_id"].unique()) - VALID_TIER_IDS
    if bad_tiers:
        raise ValueError(f"Unexpected target_tier_id values: {bad_tiers}")

    mismatched = df[df["target_tier"].map(TIER_NAME_TO_ID) != df["target_tier_id"]]
    if len(mismatched) > 0:
        raise ValueError(
            f"{len(mismatched)} rows have inconsistent target_tier/target_tier_id"
        )

    over = df[df["step_index"] > df["total_steps"]]
    if len(over) > 0:
        raise ValueError(f"{len(over)} rows have step_index > total_steps")


def trajectory_key(df: pd.DataFrame) -> pd.Series:
    """Return the trajectory group key for each row: (benchmark, instance_id)."""
    return df["benchmark"].astype(str) + "||" + df["instance_id"].astype(str)


def trajectory_grouped_kfold(
    df: pd.DataFrame,
    n_splits: int = 5,
    seed: int = 42,
) -> Iterator[tuple[pd.DataFrame, pd.DataFrame]]:
    """Yield (train, test) splits grouped by trajectory, stratified by workload.

    No trajectory appears in both train and test within a fold.
    """
    groups = trajectory_key(df)
    unique_groups = groups.unique()
    group_lookup = {g: i for i, g in enumerate(unique_groups)}

    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    row_groups = np.array([group_lookup[g] for g in groups])

    for train_idx, test_idx in cv.split(df, y=df["benchmark"], groups=row_groups):
        yield df.iloc[train_idx].copy(), df.iloc[test_idx].copy()


def trajectory_grouped_split(
    df: pd.DataFrame,
    test_size: float = 0.2,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Single train/test split grouped by trajectory."""
    groups = trajectory_key(df)
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(splitter.split(df, groups=groups))
    return df.iloc[train_idx].copy(), df.iloc[test_idx].copy()
