"""pass@k and pass^k from n trials with c successes per task. Day 4 lab.

pass@k: the chance that at least one of k trials succeeds. Unbiased estimator from Chen et al. (2021):
    1 - C(n-c, k) / C(n, k)
pass^k: the chance that all k trials succeed (Yao et al., tau-bench, 2024). Estimated per task as
    C(c, k) / C(n, k)
Both are averaged over tasks. Use pass@k when a person picks the best of several attempts; use pass^k when the system
must get it right every time, which is what an unattended agent needs.
"""
from __future__ import annotations

from math import comb


def pass_at_k(n: int, c: int, k: int) -> float:
    # >>> lab day=4
    if k > n:
        raise ValueError("k cannot exceed the number of trials")
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)
    # === stub
    # raise NotImplementedError("Day 4 lab: unbiased pass@k")
    # <<< lab


def pass_hat_k(n: int, c: int, k: int) -> float:
    # >>> lab day=4
    if k > n:
        raise ValueError("k cannot exceed the number of trials")
    return comb(c, k) / comb(n, k)
    # === stub
    # raise NotImplementedError("Day 4 lab: pass^k, the chance all k trials succeed")
    # <<< lab


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0
