"""Percentage rollouts. Day 8 lab.

Bucketing must be deterministic: the same ticket (or customer) always lands in the same bucket, so a retry or a resumed
run never flips between versions, and raising the percentage only adds tickets, never swaps them.
"""
from __future__ import annotations

import hashlib

from .config import Settings


def bucket(key: str, salt: str) -> int:
    """A stable bucket in [0, 10000) for this key. The salt keeps different rollouts independent."""
    # >>> lab day=8
    digest = hashlib.sha256(f"{salt}:{key}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % 10_000
    # === stub
    # raise NotImplementedError("Day 8 lab: hash salt and key into a stable bucket")
    # <<< lab


def in_rollout(key: str, percent: float, salt: str) -> bool:
    return bucket(key, salt) < percent * 100


def choose_prompt_version(ticket_id: str, s: Settings) -> str:
    """Candidate prompt for `rollout_percent` of tickets, the current one for the rest."""
    if s.candidate_prompt_version and in_rollout(ticket_id, s.rollout_percent, salt=s.candidate_prompt_version):
        return s.candidate_prompt_version
    return s.prompt_version
