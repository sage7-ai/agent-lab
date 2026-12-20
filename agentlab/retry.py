"""Retries for the tools the agent calls. Day 7 lab.

Model API calls are retried by the SDK already (max_retries). This module is for your own dependencies: the CRM, the
helpdesk, the knowledge base. Retry only what is transient, back off with jitter, cap the attempts, and make sure the
thing you retry is idempotent.
"""
from __future__ import annotations

import concurrent.futures
import random
import time
from typing import Callable, TypeVar

T = TypeVar("T")


class TransientError(Exception):
    """A failure worth retrying: a timeout, a 503, a dropped connection."""


class ToolTimeout(TransientError):
    pass


def backoff_delays(attempts: int, base: float = 0.2, cap: float = 5.0, rng: random.Random | None = None) -> list[float]:
    """'Full jitter': each delay is uniform between 0 and min(cap, base * 2**attempt)."""
    # >>> lab day=7
    rng = rng or random.Random()
    return [rng.uniform(0, min(cap, base * 2 ** i)) for i in range(attempts)]
    # === stub
    # return [0.0] * attempts  # Day 7 lab: exponential backoff with full jitter
    # <<< lab


def call_with_retry(fn: Callable[[], T], attempts: int = 3, base: float = 0.2, cap: float = 5.0,
                    sleep: Callable[[float], None] = time.sleep, rng: random.Random | None = None) -> T:
    # >>> lab day=7
    delays = backoff_delays(attempts - 1, base, cap, rng)
    for i in range(attempts):
        try:
            return fn()
        except TransientError:
            if i == attempts - 1:
                raise
            sleep(delays[i])
    raise AssertionError("unreachable")
    # === stub
    # return fn()  # Day 7 lab: retry TransientError with backoff; let every other error through at once
    # <<< lab


_pool = concurrent.futures.ThreadPoolExecutor(max_workers=8)


def with_timeout(fn: Callable[[], T], seconds: float) -> T:
    """Stop waiting after `seconds`. The work itself may keep running in its thread, which is why writes must be idempotent."""
    fut = _pool.submit(fn)
    try:
        return fut.result(timeout=seconds)
    except concurrent.futures.TimeoutError as e:
        raise ToolTimeout(f"tool did not answer within {seconds}s") from e
