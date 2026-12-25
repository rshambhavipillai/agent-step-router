"""Five features computed from messages/functions only.

Feature list (from CLAUDE.md week 2):
1. context_size   — log-scaled total character length of message contents
2. tool_call_count — number of tool_calls across all messages
3. reasoning_depth — count of reasoning-indicator keywords in text
4. output_format  — binary: does the step involve code
5. step_position  — clipped & scaled step_index (no total_steps — unknown at routing time)
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

FEATURE_NAMES = [
    "context_size",
    "tool_call_count",
    "reasoning_depth",
    "output_format",
    "step_position",
]

_REASON_KEYWORDS = re.compile(
    r"\b(?:think|reason|explain|analy[sz]e|consider|step by step|carefully|debug"
    r"|fix|implement|code|function|class|error|bug|test)\b",
    re.IGNORECASE,
)

_CODE_PATTERNS = re.compile(
    r"```|(?:^|\s)def\s|(?:^|\s)class\s|(?:^|\s)import\s",
    re.MULTILINE,
)


def _get_messages(row: pd.Series) -> list[dict]:
    msgs = row["messages"]
    if isinstance(msgs, list):
        return msgs
    return []


def _msg_content_text(msg: dict) -> str:
    content = msg.get("content")
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                parts.append(part.get("text", ""))
        return " ".join(parts)
    return str(content)


def context_size(messages: list[dict]) -> float:
    total = sum(len(_msg_content_text(m)) for m in messages)
    return float(np.log1p(total))


def tool_call_count(messages: list[dict]) -> int:
    return sum(len(m.get("tool_calls") or []) for m in messages)


def reasoning_depth(messages: list[dict]) -> int:
    text_parts = []
    for m in messages:
        role = m.get("role", "")
        if role in ("user", "system", "assistant"):
            text_parts.append(_msg_content_text(m))
    full_text = " ".join(text_parts)
    return len(_REASON_KEYWORDS.findall(full_text))


def output_format(messages: list[dict], functions: list[dict] | None) -> int:
    if functions:
        return 1
    for m in messages:
        role = m.get("role", "")
        if role in ("user", "system"):
            text = _msg_content_text(m)
            if _CODE_PATTERNS.search(text):
                return 1
    return 0


def step_position(step_index: int) -> float:
    return min(step_index, 10) / 10.0


def extract_row_features(row: pd.Series) -> dict[str, float]:
    msgs = _get_messages(row)
    funcs = row.get("functions")
    if not isinstance(funcs, list):
        funcs = None
    si = row.get("step_index", 1)
    return {
        "context_size": context_size(msgs),
        "tool_call_count": float(tool_call_count(msgs)),
        "reasoning_depth": float(reasoning_depth(msgs)),
        "output_format": float(output_format(msgs, funcs)),
        "step_position": step_position(si),
    }


def extract_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract all five features from a question bank DataFrame.

    Returns a DataFrame with columns matching FEATURE_NAMES, same index as df.
    Uses only messages, functions, and step_index — no metadata leakage.
    """
    records = [extract_row_features(row) for _, row in df.iterrows()]
    return pd.DataFrame(records, index=df.index, columns=FEATURE_NAMES)
