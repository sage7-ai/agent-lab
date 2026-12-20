"""Measuring what users wait for. Day 5 lab.

Two numbers matter for a streamed response: time to first token (TTFT: when the user sees something) and total time.
Report percentiles, not averages: the slow tail is what users remember.
"""
from __future__ import annotations

import math
import time


def percentile(values: list[float], p: float) -> float:
    """Nearest-rank percentile, p in (0, 100]."""
    # >>> lab day=5
    if not values:
        raise ValueError("no values")
    ordered = sorted(values)
    rank = max(1, math.ceil(p / 100 * len(ordered)))
    return ordered[rank - 1]
    # === stub
    # raise NotImplementedError("Day 5 lab: nearest-rank percentile")
    # <<< lab


def summarize(samples: list[dict]) -> dict:
    """samples: [{'ttft_ms': .., 'total_ms': .., 'output_tokens': ..}, ...]"""
    ttft = [s["ttft_ms"] for s in samples if s.get("ttft_ms") is not None]
    total = [s["total_ms"] for s in samples]
    tps = [s["output_tokens"] / (s["total_ms"] / 1000) for s in samples if s["total_ms"] > 0]
    return {
        "n": len(samples),
        "ttft_p50_ms": percentile(ttft, 50) if ttft else None,
        "ttft_p95_ms": percentile(ttft, 95) if ttft else None,
        "total_p50_ms": percentile(total, 50),
        "total_p95_ms": percentile(total, 95),
        "output_tokens_per_s_p50": percentile(tps, 50) if tps else None,
    }


def measure_stream(client, params: dict) -> dict:
    """Stream one request and time the first visible text. Thinking is not shown by default on current Claude models,
    so the first text delta can arrive well after the first event: measure what the user sees."""
    t0 = time.perf_counter()
    first = None
    with client.messages.stream(**params) as stream:
        for event in stream:
            if first is None and event.type == "content_block_delta" and getattr(event.delta, "type", "") == "text_delta":
                first = time.perf_counter()
        final = stream.get_final_message()
    end = time.perf_counter()
    u = final.usage
    return {
        "ttft_ms": None if first is None else (first - t0) * 1000,
        "total_ms": (end - t0) * 1000,
        "output_tokens": u.output_tokens,
        "usage": {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
                  "cache_creation_input_tokens": u.cache_creation_input_tokens or 0,
                  "cache_read_input_tokens": u.cache_read_input_tokens or 0},
        "text": "".join(b.text for b in final.content if b.type == "text"),
        "model": final.model,
    }
