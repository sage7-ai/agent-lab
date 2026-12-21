"""Layer 9: cost and latency (Day 9).

An agent re-sends its whole conversation on every call, so the input side dominates: a 40-turn run pays for turn 1's
tokens forty times. Three levers, in the order they usually pay off:

1. **Prefix caching.** Keep tools, system prompt and earlier turns byte-identical so the provider can serve them from
   cache. On the Claude API a cache read costs 0.1x the base input price (0.05x on Opus 5.5 and Sonnet 5.5) and a
   5-minute cache write 1.25x (docs, checked 2026-12-20). Manus called the KV-cache hit rate "the single most important
   metric for a production-stage AI agent" (July 2025). Anything that rewrites the prefix (a timestamp in the system
   prompt, reordered tools, an early context edit) turns cheap reads back into full-price writes.
2. **Routing.** Send each step to the cheapest model that does it well: classification and extraction to a small
   model, planning and hard edits to a large one. Measure it; don't assume it.
3. **Budgets.** A hard cap per run (the loop's max_cost_usd) answers "what is the most one run can cost?".

Prices below are list prices per million tokens from the Claude API docs, checked 2026-12-20. They change: read them
from configuration in production, and re-check before you quote them.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

PER_MILLION = 1_000_000

# model: (input, output, cache write 5m, cache read)   USD per million tokens, Claude API list prices, 2026-12-20
PRICES: dict[str, tuple[float, float, float, float]] = {
    "claude-opus-5-5": (4.00, 20.00, 5.00, 0.20),
    "claude-sonnet-5-5": (2.00, 10.00, 2.50, 0.10),
    "claude-haiku-5-5": (0.10, 0.50, 0.125, 0.01),   # prompts up to 100,000 tokens
    "scripted-model": (2.00, 10.00, 2.50, 0.20),     # the offline labs' model, priced like a mid-size model
}


@dataclass
class Pricing:
    prices: dict[str, tuple[float, float, float, float]] = field(default_factory=lambda: dict(PRICES))

    def cost(self, model: str, usage: dict[str, Any]) -> float:
        """USD for one call. input_tokens excludes cached tokens; cache reads and writes are priced separately."""
        # >>> lab harness=9
        if model not in self.prices:
            raise KeyError(f"no price for {model!r}: add it to the price table rather than guessing")
        p_in, p_out, p_write, p_read = self.prices[model]
        return (usage.get("input_tokens", 0) * p_in + usage.get("output_tokens", 0) * p_out
                + usage.get("cache_creation_input_tokens", 0) * p_write
                + usage.get("cache_read_input_tokens", 0) * p_read) / PER_MILLION
        # === stub
        # p_in, p_out, _, _ = self.prices[model]   # Day 9 lab: cache reads and writes are ignored, so the bill is wrong
        # return (usage.get("input_tokens", 0) * p_in + usage.get("output_tokens", 0) * p_out) / PER_MILLION
        # <<< lab


@dataclass
class Meter:
    """Accumulates cost and cache statistics across every call in a run. The loop's budget reads total_usd."""

    pricing: Pricing = field(default_factory=Pricing)
    total_usd: float = 0.0
    calls: int = 0
    cache_read: int = 0
    uncached_input: int = 0

    def add(self, model: str, usage: dict[str, Any]) -> float:
        c = self.pricing.cost(model, usage)
        self.total_usd += c
        self.calls += 1
        self.cache_read += int(usage.get("cache_read_input_tokens", 0) or 0)
        self.uncached_input += int(usage.get("input_tokens", 0) or 0) + int(usage.get("cache_creation_input_tokens", 0) or 0)
        return c

    def hit_rate(self) -> float:
        """Share of input tokens served from cache: cache reads / all input tokens."""
        # >>> lab harness=9
        total = self.cache_read + self.uncached_input
        return self.cache_read / total if total else 0.0
        # === stub
        # return 0.0   # Day 9 lab
        # <<< lab


@dataclass
class Router:
    """Pick a model per step. `rules` maps a step kind to a model; anything else goes to `default`."""

    rules: dict[str, str] = field(default_factory=lambda: {"classify": "claude-haiku-5-5", "extract": "claude-haiku-5-5",
                                                           "summarize": "claude-sonnet-5-5"})
    default: str = "claude-opus-5-5"

    def pick(self, kind: str) -> str:
        return self.rules.get(kind, self.default)


def percentile(values: list[float], p: float) -> float:
    """Nearest-rank percentile, the way latency SLOs are usually stated (p50, p95)."""
    if not values:
        raise ValueError("no values")
    s = sorted(values)
    k = max(1, -(-len(s) * p // 100))   # ceil(n * p / 100), at least 1
    return s[int(k) - 1]
