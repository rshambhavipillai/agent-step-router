"""Cost model for per-step routing decisions.

Reads tier pricing from TwinRouterBench's main.pricing module (requires
``pip install -e ./TwinRouterBench``). Provides both cache-ignored and
cache-aware cost calculations.

The dataset has no per-step output token counts. We use a fallback of 500
output tokens per step, matching TwinRouterBench's ``_FALLBACK_OUTPUT_TOKENS``.
"""

from __future__ import annotations

from dataclasses import dataclass

from main.pricing import (
    TIER_CACHE_READ_USD_PER_1M,
    TIER_CACHE_WRITE_USD_PER_1M,
    TIER_INPUT_USD_PER_1M,
    TIER_OUTPUT_USD_PER_1M,
)
from main.tiers import PUBLIC_TIERS

FALLBACK_OUTPUT_TOKENS = 500

TIERS: tuple[str, ...] = PUBLIC_TIERS


def _validate_tier(tier: str) -> None:
    if tier not in TIER_OUTPUT_USD_PER_1M:
        raise ValueError(f"Unknown tier: {tier!r}; expected one of {TIERS}")


def _validate_nonneg(name: str, val: int) -> None:
    if val < 0:
        raise ValueError(f"{name} must be non-negative, got {val}")


def step_cost_cache_ignored(tier: str, input_tokens: int, output_tokens: int) -> float:
    """Cost when all prompt tokens are billed at input price (no cache)."""
    _validate_tier(tier)
    _validate_nonneg("input_tokens", input_tokens)
    _validate_nonneg("output_tokens", output_tokens)
    return (
        input_tokens * TIER_INPUT_USD_PER_1M[tier]
        + output_tokens * TIER_OUTPUT_USD_PER_1M[tier]
    ) / 1_000_000


def step_cost_cache_aware(
    tier: str,
    output_tokens: int,
    *,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
) -> float:
    """Cost with explicit cache read/write token split.

    Under the benchmark's modelling assumption, input_tokens is always 0
    (every prompt token is either cache_read or cache_write).
    """
    _validate_tier(tier)
    _validate_nonneg("output_tokens", output_tokens)
    _validate_nonneg("cache_read_tokens", cache_read_tokens)
    _validate_nonneg("cache_write_tokens", cache_write_tokens)
    return (
        cache_read_tokens * TIER_CACHE_READ_USD_PER_1M[tier]
        + cache_write_tokens * TIER_CACHE_WRITE_USD_PER_1M[tier]
        + output_tokens * TIER_OUTPUT_USD_PER_1M[tier]
    ) / 1_000_000


@dataclass(frozen=True)
class StepTokens:
    """Token counts for a single step, used by trajectory_cost."""

    prompt_tokens: int
    output_tokens: int


def trajectory_cost(
    tier_sequence: list[str],
    step_tokens: list[StepTokens],
) -> tuple[float, float]:
    """Compute (cache_ignored_cost, cache_aware_cost) for a tier sequence.

    Cache rules (matching TwinRouterBench's grader):
    - First step: cold start, all prompt tokens billed as cache_write.
    - Same tier as previous step: prefix = previous prompt tokens billed as
      cache_read, delta billed as cache_write.
    - Tier switch: cold start, all prompt tokens billed as cache_write.
    """
    if len(tier_sequence) != len(step_tokens):
        raise ValueError(
            f"tier_sequence length {len(tier_sequence)} != "
            f"step_tokens length {len(step_tokens)}"
        )

    total_ignored = 0.0
    total_aware = 0.0

    for i, (tier, tokens) in enumerate(zip(tier_sequence, step_tokens)):
        _validate_tier(tier)
        total_ignored += step_cost_cache_ignored(tier, tokens.prompt_tokens, tokens.output_tokens)

        if i == 0 or tier_sequence[i - 1] != tier:
            total_aware += step_cost_cache_aware(
                tier,
                tokens.output_tokens,
                cache_write_tokens=tokens.prompt_tokens,
            )
        else:
            prev_prompt = step_tokens[i - 1].prompt_tokens
            cache_read = min(prev_prompt, tokens.prompt_tokens)
            cache_write = max(tokens.prompt_tokens - prev_prompt, 0)
            total_aware += step_cost_cache_aware(
                tier,
                tokens.output_tokens,
                cache_read_tokens=cache_read,
                cache_write_tokens=cache_write,
            )

    return total_ignored, total_aware


def round_trip_switch_cost(from_tier: str, to_tier: str, context_tokens: int) -> float:
    """Cost penalty for switching from_tier -> to_tier -> from_tier (two cache misses).

    Each switch replaces a warm cache_read with a cold cache_write. The round-trip
    cost is the extra spend for going out and coming back.
    """
    _validate_tier(from_tier)
    _validate_tier(to_tier)
    _validate_nonneg("context_tokens", context_tokens)
    return (
        (TIER_CACHE_WRITE_USD_PER_1M[to_tier] - TIER_CACHE_READ_USD_PER_1M[from_tier])
        + (TIER_CACHE_WRITE_USD_PER_1M[from_tier] - TIER_CACHE_READ_USD_PER_1M[to_tier])
    ) * context_tokens / 1_000_000


def per_step_saving(
    from_tier: str,
    to_tier: str,
    context_tokens: int,
    output_tokens: int = FALLBACK_OUTPUT_TOKENS,
) -> float:
    """Per-step cost difference: warm-on-from_tier minus warm-on-to_tier.

    Positive means to_tier is cheaper (downgrade saves money).
    """
    _validate_tier(from_tier)
    _validate_tier(to_tier)
    _validate_nonneg("context_tokens", context_tokens)
    _validate_nonneg("output_tokens", output_tokens)
    return (
        (TIER_CACHE_READ_USD_PER_1M[from_tier] - TIER_CACHE_READ_USD_PER_1M[to_tier])
        * context_tokens
        + (TIER_OUTPUT_USD_PER_1M[from_tier] - TIER_OUTPUT_USD_PER_1M[to_tier])
        * output_tokens
    ) / 1_000_000


def tier_prices() -> dict[str, dict[str, float]]:
    """Return the full price table for display/debugging."""
    return {
        tier: {
            "input_per_m": TIER_INPUT_USD_PER_1M[tier],
            "cache_read_per_m": TIER_CACHE_READ_USD_PER_1M[tier],
            "cache_write_per_m": TIER_CACHE_WRITE_USD_PER_1M[tier],
            "output_per_m": TIER_OUTPUT_USD_PER_1M[tier],
        }
        for tier in TIERS
    }
