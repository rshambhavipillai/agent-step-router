"""Decide whether each model switch saved or wasted money.

A switch is compared with staying on the previous model for the same steps and tokens.
Steps in the middle keep the cache use that the log shows. Only the step right after a
switch is different: a model that stays would have found the conversation in its cache.
If the session goes back to the first model, that return step belongs to the same trip.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from datetime import timedelta
from pathlib import Path

from switchcheck.logs import Step

DEFAULT_PRICES = Path(__file__).with_name("prices.json")


@dataclass(frozen=True)
class Switch:
    """One switch, or a trip to another model and back."""

    first_step: int
    last_step: int
    old: str
    new: str
    returned: bool
    cheaper_model: bool | None
    saved: float | None
    reloaded_tokens: int
    cache_lost: str | None = None


class Prices:
    """Prices in USD per million tokens, looked up by model id."""

    def __init__(self, path: Path = DEFAULT_PRICES) -> None:
        data = json.loads(path.read_text(encoding="utf-8"))
        self.checked = data.get("checked", "unknown date")
        self._models = data["models"]
        self.compare: list[str] = data.get("compare", [])

    def find(self, model: str) -> dict | None:
        """Match the exact id, ignoring a date or context-window ending."""
        plain = re.sub(r"\[.*\]$", "", model)
        return self._models.get(plain) or self._models.get(re.sub(r"-\d{8}$", "", plain))

    def name(self, model: str) -> str:
        found = self.find(model)
        return found["name"] if found else model

    def cost(self, step: Step, model: str | None = None) -> float | None:
        """Cost of a step in USD, on its own model or on another one."""
        price = self.find(model or step.model)
        if price is None:
            return None
        long = price.get("long_prompt")
        if long and step.prompt > long["over_tokens"]:
            price = long
        return (
            step.input * price["input"] + step.read * price["read"]
            + step.write_5m * price["write_5m"] + step.write_1h * price["write_1h"]
            + step.output * price["output"]
        ) / 1_000_000


def cache_lost(before: Step, step: Step) -> str | None:
    """Why the old model would have had to read everything again too, if it would."""
    lifetime = timedelta(hours=1) if before.write_1h or step.write_1h else timedelta(minutes=5)
    if before.time and step.time and step.time - before.time > lifetime:
        return "expired"
    if step.cached < before.cached:  # the conversation was compacted or cleared
        return "shortened"
    return None


def if_stayed(before: Step, step: Step) -> Step:
    """The same step as if the model had not changed, so its cache was still warm."""
    if cache_lost(before, step):
        return step
    read = max(step.read, before.cached)
    new = step.cached - read
    if step.write_1h:
        return replace(step, read=read, write_5m=0, write_1h=new)
    return replace(step, read=read, write_5m=new)


def _segments(steps: list[Step]) -> list[tuple[int, int]]:
    """Runs of consecutive steps on one model, as (first, last) positions."""
    starts = [i for i, s in enumerate(steps) if i == 0 or s.model != steps[i - 1].model]
    return [(a, b - 1) for a, b in zip(starts, [*starts[1:], len(steps)], strict=True)]


def judge(steps: list[Step], prices: Prices) -> list[Switch]:
    """Compare every switch with staying on the model used before it."""
    segments = _segments(steps)
    switches = []
    i = 1
    while i < len(segments):
        first, last = segments[i]
        old, new = steps[first - 1].model, steps[first].model
        returned = i + 1 < len(segments) and steps[last + 1].model == old
        end = last + 1 if returned else last

        stayed = [
            if_stayed(steps[k - 1], steps[k]) if k in (first, last + 1) else steps[k]
            for k in range(first, end + 1)
        ]
        old_price, new_price = prices.find(old), prices.find(new)
        saved = cheaper = None
        if old_price and new_price:
            saved = sum(prices.cost(s, old) for s in stayed)
            saved -= sum(prices.cost(s) for s in steps[first:end + 1])
            cheaper = new_price["output"] < old_price["output"]
        switches.append(Switch(
            first_step=first + 1, last_step=last + 1, old=old, new=new, returned=returned,
            cheaper_model=cheaper, saved=saved,
            reloaded_tokens=sum(
                s.read - real.read for s, real in zip(stayed, steps[first:end + 1], strict=True)
            ),
            cache_lost=cache_lost(steps[first - 1], steps[first]),
        ))
        i += 2 if returned else 1
    return switches


def whole_session_cost(steps: list[Step], model: str, prices: Prices) -> float | None:
    """Cost of the session if one model had done every step with the same tokens."""
    if prices.find(model) is None:
        return None
    total = 0.0
    for i, step in enumerate(steps):
        switched = i > 0 and step.model != steps[i - 1].model
        total += prices.cost(if_stayed(steps[i - 1], step) if switched else step, model)
    return total
