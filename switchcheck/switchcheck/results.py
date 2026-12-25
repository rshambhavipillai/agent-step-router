"""Store compare results on this computer, and recognise the type of a task."""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path

# Checked in this order; the first match wins. This is a rough guess from words.
TASK_TYPES: dict[str, str] = {
    "tests": r"\b(add|write|create|improve|missing)\b.*\btests?\b",
    "docs": r"\b(readme|docs?|documentation|docstrings?|comments?|typos?)\b",
    "bug fix": r"\b(fix|bugs?|errors?|broken|crash(es)?|fails?|failing|wrong|incorrect)\b",
    "refactor": r"\b(refactor|clean ?up|simplify|rename|restructure|reorgani[sz]e|split)\b",
    "feature": r"\b(add|build|create|implement|support|make|write|new)\b",
    "question": r"^\s*(what|why|how|where|when|which|who|explain|describe|does|is|can)\b|\?\s*$",
}
OTHER = "other"


@dataclass(frozen=True)
class Run:
    """One attempt by one model at one task."""

    time: str
    project: str
    task: str
    task_type: str
    model: str
    passed: bool
    cost: float
    seconds: float


def guess_type(task: str) -> str:
    """Guess the task type from its words."""
    if re.search(TASK_TYPES["question"], task, re.IGNORECASE) and not re.match(
        r"\s*(can|could) you\b", task, re.IGNORECASE
    ):
        return "question"
    for name, pattern in TASK_TYPES.items():
        if name != "question" and re.search(pattern, task, re.IGNORECASE):
            return name
    return OTHER


def results_file() -> Path:
    """Where results are kept. SWITCHCHECK_HOME changes the folder."""
    home = os.environ.get("SWITCHCHECK_HOME")
    return (Path(home) if home else Path.home() / ".switchcheck") / "results.jsonl"


def save_run(run: Run) -> None:
    path = results_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(run), ensure_ascii=False) + "\n")


def load_runs() -> list[Run]:
    """Read saved runs, skipping damaged lines."""
    path = results_file()
    if not path.is_file():
        return []
    runs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            runs.append(Run(**json.loads(line)))
        except (json.JSONDecodeError, TypeError):
            continue
    return runs
