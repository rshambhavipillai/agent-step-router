"""Read the steps of a Claude Code session from its local JSONL log.

Only model names, token counts and times are kept. Message text is never stored or shown.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


@dataclass(frozen=True)
class Step:
    """One model reply: which model wrote it and which tokens were billed."""

    model: str
    time: datetime | None
    input: int
    read: int
    write_5m: int
    write_1h: int
    output: int

    @property
    def cached(self) -> int:
        """Tokens that went through the cache, read or written."""
        return self.read + self.write_5m + self.write_1h

    @property
    def prompt(self) -> int:
        return self.input + self.cached


@dataclass(frozen=True)
class Session:
    path: Path
    steps: list[Step]
    fast_steps: int


def projects_dir() -> Path:
    """Folder where Claude Code keeps its session logs."""
    home = os.environ.get("CLAUDE_CONFIG_DIR")
    return (Path(home) if home else Path.home() / ".claude") / "projects"


def find_sessions(root: Path) -> list[Path]:
    """Main session logs, newest first. Subagent logs sit in deeper folders."""
    return sorted(root.glob("*/*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)


def _time(text: object) -> datetime | None:
    try:
        return datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    except ValueError:
        return None


def _step(record: dict) -> Step | None:
    message = record.get("message")
    if not isinstance(message, dict):
        return None
    usage, model = message.get("usage"), message.get("model")
    if not isinstance(usage, dict) or not model or model == "<synthetic>":
        return None
    detail = usage.get("cache_creation") or {}
    written = usage.get("cache_creation_input_tokens") or 0
    long_lived = detail.get("ephemeral_1h_input_tokens") or 0
    step = Step(
        model=model, time=_time(record.get("timestamp")), input=usage.get("input_tokens") or 0,
        read=usage.get("cache_read_input_tokens") or 0, write_5m=max(written - long_lived, 0),
        write_1h=long_lived, output=usage.get("output_tokens") or 0,
    )
    return step if step.prompt else None


def read_session(path: Path) -> Session:
    """Return the main conversation's steps in order.

    Claude Code writes one line per content block, so a reply can appear several times
    with the same message id. The last line wins. Subagent lines are skipped because
    they are separate conversations with their own cache.
    """
    steps: dict[str, Step] = {}
    fast = set()
    with path.open(encoding="utf-8", errors="replace") as f:
        for number, line in enumerate(f):
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(record, dict) or record.get("type") != "assistant":
                continue
            step = None if record.get("isSidechain") else _step(record)
            if step:
                key = record["message"].get("id") or f"line-{number}"
                steps[key] = step
                if record["message"]["usage"].get("speed") == "fast":
                    fast.add(key)
    return Session(path, list(steps.values()), len(fast))
