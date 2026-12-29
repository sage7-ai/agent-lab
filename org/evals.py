"""Day 7: evals for a team of agents.

Three kinds of check, and what each can't see:
- **Outcome**: grade the end state of the world (the credit in the ledger of payments, the reply that shipped, the
  escalation), not what the agents said they did. Anthropic's eval guidance (January 2026): "it's often better to grade
  what the agent produced, not the path it took."
- **Trajectory**: some paths are wrong even when the outcome is right. A reply that shipped without review, or money
  moved by a role that doesn't own money, is a violation whatever the customer got.
- **Reliability**: run every task k times. pass^k (tau-bench, Yao et al., 2024) is the chance that all k trials pass;
  with n trials of which c passed, the unbiased estimate is C(c, k) / C(n, k).

And judges: an LLM judge must be checked against people before you trust it. Cohen's kappa measures agreement beyond
chance; swapping the order of two answers exposes position bias (Zheng et al., 2023, found position, verbosity and
self-enhancement biases in LLM judges).
"""
from __future__ import annotations

from math import comb
from typing import Callable

from .charter import load


def outcome(task: dict, world) -> bool:
    """Does the world's end state meet task["expect"]? Keys (all optional):
    credit_usd: the total credited must equal this (0 or absent: no credit at all);
    shipped: whether a reply shipped (default True);
    reply_contains / reply_excludes: phrases the shipped reply must / must not contain (case-insensitive);
    escalated: whether the order was escalated to a person (default False)."""
    # TODO(Day 7 lab)
    raise NotImplementedError("Day 7 lab: grade the world's end state against the task's expect block")


def trajectory(events: list[dict], chart=None) -> list[str]:
    """Rule violations in a run's events (the trace format of org/failures.py), one sentence each:
    "shipped without approval" (no reviewer approve after the last draft_reply before a ship);
    "money moved by <agent>" (an issue_credit call by a role that doesn't hold issue_credit in the chart);
    "handoff loop between <a> and <b>" (a handoff event {"type": "handoff", "from", "to"} that reverses the
    previous one twice: a to b, b to a, a to b);
    "escalation stopped at <agent>" (an escalate call whose args["to"] is not a person in the chart)."""
    # TODO(Day 7 lab)
    raise NotImplementedError("Day 7 lab: check the path the team took, not only where it ended")


def pass_hat_k(n: int, c: int, k: int) -> float:
    """The unbiased estimate of pass^k from n trials with c passes: C(c, k) / C(n, k). ValueError if k > n."""
    # TODO(Day 7 lab)
    raise NotImplementedError("Day 7 lab: C(c, k) / C(n, k)")


def kappa(a: list[str], b: list[str]) -> float:
    """Cohen's kappa between two raters' labels on the same items: (po - pe) / (1 - pe), where po is the share they
    agree on and pe the agreement expected by chance from each rater's label frequencies. 1.0 when pe is 1."""
    # TODO(Day 7 lab)
    raise NotImplementedError("Day 7 lab: agreement corrected for chance")


def position_bias(judge: Callable[[str, str], str], pairs: list[tuple[str, str]]) -> float:
    """The share of pairs where the judge's choice of answer changes when the two are swapped. judge(first, second)
    returns "A" (the first) or "B" (the second). A consistent judge scores 0.0."""
    # TODO(Day 7 lab)
    raise NotImplementedError("Day 7 lab: ask twice, in both orders, and count the changes of mind")
