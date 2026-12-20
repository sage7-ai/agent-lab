"""What a call costs, from its usage block. Day 1 lab.

Prices are US dollars per million tokens, from the Claude pricing page (checked 2026-12-18). Re-check them before you
rely on them: prices change, and a fallback can serve a request on a different model (read response.model).
"""
from __future__ import annotations

# input, output, cache read. Cache writes are priced as multiples of input (5-minute TTL: 1.25x).
PRICES: dict[str, dict[str, float]] = {
    "claude-opus-5-5": {"input": 4.00, "output": 20.00, "cache_read": 0.20},
    "claude-sonnet-5-5": {"input": 2.00, "output": 10.00, "cache_read": 0.10},
    "claude-haiku-5-5": {"input": 0.10, "output": 0.50, "cache_read": 0.01},
    # Models a server-side refusal fallback may route to. Check the pricing page for the current list.
    "claude-opus-5": {"input": 5.00, "output": 25.00, "cache_read": 0.50},
    "claude-opus-4-8": {"input": 5.00, "output": 25.00, "cache_read": 0.50},
    "claude-sonnet-5": {"input": 2.00, "output": 10.00, "cache_read": 0.20},
    "claude-fable-5-2": {"input": 8.00, "output": 40.00, "cache_read": 0.20},
    "claude-fable-5-1": {"input": 10.00, "output": 50.00, "cache_read": 0.25},
}
# Claude Haiku 5.5 charges more when the prompt is over 100K tokens.
LONG_PROMPT_TOKENS = 100_000
PRICES_LONG: dict[str, dict[str, float]] = {
    "claude-haiku-5-5": {"input": 0.50, "output": 2.50, "cache_read": 0.05},
}
CACHE_WRITE_5M = 1.25


def cost_usd(usage: dict, model: str) -> float:
    """Dollar cost of one response.

    usage has four counters, and they do not overlap: input_tokens (uncached input), cache_creation_input_tokens
    (input written to the cache), cache_read_input_tokens (input served from the cache) and output_tokens (which include
    thinking tokens).
    """
    # >>> lab day=1
    prompt = sum(usage.get(k, 0) for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
    p = PRICES_LONG[model] if model in PRICES_LONG and prompt > LONG_PROMPT_TOKENS else PRICES[model]
    per = 1_000_000
    return (
        usage.get("input_tokens", 0) * p["input"] / per
        + usage.get("cache_creation_input_tokens", 0) * p["input"] * CACHE_WRITE_5M / per
        + usage.get("cache_read_input_tokens", 0) * p["cache_read"] / per
        + usage.get("output_tokens", 0) * p["output"] / per
    )
    # === stub
    # raise NotImplementedError("Day 1 lab: price all four usage counters")
    # <<< lab


_MOST_EXPENSIVE = max(PRICES, key=lambda m: PRICES[m]["output"])


def price_lines(lines: list[tuple[str, dict]]) -> tuple[float, bool]:
    """Total cost of a response's billed attempts, as (model, usage) pairs from llm.usage_lines.

    A model missing from PRICES is priced at the most expensive known rates and flagged as an estimate, so a surprise
    fallback model can never crash a run or slip past the budget check.
    """
    total, estimated = 0.0, False
    for model, usage in lines:
        if model in PRICES:
            total += cost_usd(usage, model)
        else:
            total += cost_usd(usage, _MOST_EXPENSIVE)
            estimated = True
    return total, estimated
