"""Precompute the careful router's decisions for the demo's "Try it" tab.

A real request arrives inside a longer conversation, and the router reads all of it.
So the demo starts from a typical benchmark step (median clues for one kind of
assistant at one stage) and adds the task words and code found in the visitor's text.
Saving every combination means the live app needs no machine-learning packages.

Usage: python scripts/export_playground.py
Writes results/playground.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.run_confidence import choose_level
from src.eval.data import TIER_ID_TO_NAME, load_question_bank
from src.router.features import FEATURE_NAMES, extract_features
from src.router.models import EQUAL_WEIGHT, LGBMRouter
from src.router.policies import cheapest_confident_tier

ASSISTANTS = {"bfcl": "tools", "qmsum": "meetings", "swebench": "coding"}
STAGES = {"start": (1, 1), "middle": (2, 5), "late": (6, 99)}
MAX_EXTRA_WORDS = 30


def typical_steps(df: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    """Return median clues per assistant and stage, skipping stages that never occur."""
    rows = []
    for benchmark, assistant in ASSISTANTS.items():
        for stage, (first, last) in STAGES.items():
            mask = (df["benchmark"] == benchmark) & df["step_index"].between(first, last)
            if mask.any():
                clues = features[mask].median().round(6)
                rows.append({"assistant": assistant, "stage": stage, **clues,
                             "steps_seen": int(mask.sum())})
    return pd.DataFrame(rows)


def build_grid(typical: pd.DataFrame) -> pd.DataFrame:
    """Combine each typical step with every possible amount of visitor text."""
    extra = pd.DataFrame({"extra_words": range(MAX_EXTRA_WORDS + 1)})
    code = pd.DataFrame({"has_code": [0, 1]})
    grid = typical.merge(extra, how="cross").merge(code, how="cross")
    grid["reasoning_depth"] += grid["extra_words"]
    grid["output_format"] = np.maximum(grid["output_format"].round(), grid["has_code"])
    return grid


def main() -> None:
    df = load_question_bank()
    features = extract_features(df)
    df["prompt_tokens"] = [len(str(m)) // 4 for m in df["messages"]]
    level = choose_level(df, features, LGBMRouter)
    model = LGBMRouter(EQUAL_WEIGHT).fit(features, df["target_tier_id"].to_numpy())

    grid = build_grid(typical_steps(df, features))
    proba = model.predict_proba(grid[FEATURE_NAMES])
    tiers = cheapest_confident_tier(proba, level)
    grid["tier"] = [TIER_ID_TO_NAME[int(t)] for t in tiers]
    grid["small_is_enough_%"] = (100 * proba[:, 0]).round(1)
    grid["confidence_needed_%"] = 100 * level
    grid["characters"] = np.expm1(grid["context_size"]).round(-2).astype(int)
    out = Path("results/playground.csv")
    grid.drop(columns=["context_size", "step_position", "output_format"]).to_csv(out, index=False)
    print(f"Saved {len(grid)} decisions to {out}")


if __name__ == "__main__":
    main()
