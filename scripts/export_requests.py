"""Save the user's request behind each real model run, so the demo can show it.

Usage: python scripts/export_requests.py

Reads the TwinRouterBench question bank (Apache-2.0; tool-calling tasks from BFCL)
and writes only the last user message of the steps in results/live/live_steps.jsonl.
"""

from __future__ import annotations

import json
from pathlib import Path

from src.eval.data import load_question_bank

LIVE_DIR = Path("results/live")


def last_user_message(messages: list[dict]) -> str:
    """Return the request the agent is answering at this step."""
    return next(m["content"] for m in reversed(messages) if m["role"] == "user")


def main() -> None:
    with (LIVE_DIR / "live_steps.jsonl").open(encoding="utf-8") as f:
        used = {(r["task"], r["step"]) for r in map(json.loads, f) if r["status"] == "ok"}
    bank = load_question_bank()
    bank = bank[bank["benchmark"] == "bfcl"]
    requests = [
        {"task": task, "step": int(step), "request": last_user_message(messages)}
        for task, step, messages in zip(
            bank["instance_id"], bank["step_index"], bank["messages"], strict=True
        )
        if (task, step) in used
    ]
    assert len(requests) == len(used)
    out = LIVE_DIR / "live_requests.json"
    out.write_text(json.dumps(requests, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(requests)} requests to {out}")


if __name__ == "__main__":
    main()
