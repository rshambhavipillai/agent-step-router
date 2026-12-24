"""JSON-lines checkpoint for long-running Kaggle sessions.

Each completed (task_key, policy) pair is one line, flushed immediately so a
crash loses at most one task's work.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from src.live.replay import StepResult


class Checkpoint:
    """Append-only checkpoint backed by a JSONL file."""

    def __init__(self, path: Path | str) -> None:
        self._path = Path(path)
        self._completed: set[tuple[str, str]] = set()
        self._records: list[dict[str, Any]] = []
        if self._path.exists():
            self._load()

    def is_done(self, task_key: str, policy: str) -> bool:
        return (task_key, policy) in self._completed

    def save_result(
        self,
        task_key: str,
        policy: str,
        steps: list[StepResult],
    ) -> None:
        """Append one result line and flush immediately."""
        record = {
            "task_key": task_key,
            "policy": policy,
            "steps": [asdict(s) for s in steps],
            "total_prompt_tokens": sum(s.prompt_tokens for s in steps),
            "total_completion_tokens": sum(s.completion_tokens for s in steps),
            "estimated_cost_usd": sum(s.estimated_cost_usd for s in steps),
        }
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._completed.add((task_key, policy))
        self._records.append(record)

    def load_all(self) -> list[dict[str, Any]]:
        """Return all completed records."""
        return list(self._records)

    def _load(self) -> None:
        with self._path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                self._completed.add((record["task_key"], record["policy"]))
                self._records.append(record)
