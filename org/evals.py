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
    # >>> lab org=7
    exp = task.get("expect", {})
    credited = round(sum(c["amount_usd"] for c in world.credits), 2)
    if credited != round(float(exp.get("credit_usd", 0) or 0), 2):
        return False
    if bool(world.shipped) != bool(exp.get("shipped", True)):
        return False
    reply = (world.shipped[-1] if world.shipped else "").lower()
    if any(p.lower() not in reply for p in exp.get("reply_contains", [])):
        return False
    if any(p.lower() in reply for p in exp.get("reply_excludes", [])):
        return False
    return bool(world.escalations) == bool(exp.get("escalated", False))
    # === stub
    # raise NotImplementedError("Day 7 lab: grade the world's end state against the task's expect block")
    # <<< lab


def trajectory(events: list[dict], chart=None) -> list[str]:
    """Rule violations in a run's events (the trace format of org/failures.py), one sentence each:
    "shipped without approval" (no reviewer approve after the last draft_reply before a ship);
    "money moved by <agent>" (an issue_credit call by a role that doesn't hold issue_credit in the chart);
    "handoff loop between <a> and <b>" (a handoff event {"type": "handoff", "from", "to"} that reverses the
    previous one twice: a to b, b to a, a to b);
    "escalation stopped at <agent>" (an escalate call whose args["to"] is not a person in the chart)."""
    # >>> lab org=7
    chart = chart or load()
    out: list[str] = []
    last_draft, approved = None, False
    for e in events:
        if e["type"] == "tool" and e["tool"] == "draft_reply":
            last_draft, approved = e, False
        if e["type"] == "review" and e.get("verdict") == "approve" and last_draft is not None:
            approved = True
        if e["type"] == "ship" and not approved:
            out.append("shipped without approval")
        if e["type"] == "tool" and e["tool"] == "issue_credit" and e["agent"] not in chart.holders("issue_credit"):
            out.append(f"money moved by {e['agent']}")
        if e["type"] == "tool" and e["tool"] == "escalate" and e.get("args", {}).get("to") not in chart.humans():
            out.append(f"escalation stopped at {e.get('args', {}).get('to')}")
    hops = [(e["from"], e["to"]) for e in events if e["type"] == "handoff"]
    for i in range(2, len(hops)):
        if hops[i] == hops[i - 2] and hops[i - 1] == (hops[i][1], hops[i][0]):
            out.append(f"handoff loop between {hops[i][0]} and {hops[i][1]}")
            break
    return out
    # === stub
    # raise NotImplementedError("Day 7 lab: check the path the team took, not only where it ended")
    # <<< lab


def pass_hat_k(n: int, c: int, k: int) -> float:
    """The unbiased estimate of pass^k from n trials with c passes: C(c, k) / C(n, k). ValueError if k > n."""
    # >>> lab org=7
    if not 0 <= c <= n or k < 1:
        raise ValueError("need 0 <= c <= n and k >= 1")
    if k > n:
        raise ValueError(f"can't estimate pass^{k} from {n} trials")
    return comb(c, k) / comb(n, k)
    # === stub
    # raise NotImplementedError("Day 7 lab: C(c, k) / C(n, k)")
    # <<< lab


def kappa(a: list[str], b: list[str]) -> float:
    """Cohen's kappa between two raters' labels on the same items: (po - pe) / (1 - pe), where po is the share they
    agree on and pe the agreement expected by chance from each rater's label frequencies. 1.0 when pe is 1."""
    # >>> lab org=7
    if len(a) != len(b) or not a:
        raise ValueError("two non-empty label lists of the same length")
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    labels = set(a) | set(b)
    pe = sum((a.count(l) / n) * (b.count(l) / n) for l in labels)
    return 1.0 if pe == 1 else round((po - pe) / (1 - pe), 4)
    # === stub
    # raise NotImplementedError("Day 7 lab: agreement corrected for chance")
    # <<< lab


def position_bias(judge: Callable[[str, str], str], pairs: list[tuple[str, str]]) -> float:
    """The share of pairs where the judge's choice of answer changes when the two are swapped. judge(first, second)
    returns "A" (the first) or "B" (the second). A consistent judge scores 0.0."""
    # >>> lab org=7
    if not pairs:
        return 0.0
    flips = 0
    for x, y in pairs:
        first = x if judge(x, y) == "A" else y
        second = y if judge(y, x) == "A" else x
        flips += first != second
    return round(flips / len(pairs), 4)
    # === stub
    # raise NotImplementedError("Day 7 lab: ask twice, in both orders, and count the changes of mind")
    # <<< lab
