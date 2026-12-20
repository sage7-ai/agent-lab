"""Who may do what. Day 6 lab.

The model proposes; this code decides. Nothing in a prompt is a security control: an injected instruction can change what
the model asks for, never what this module allows.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

# Permission tier of every tool the agent can see. An unknown tool is denied.
TIERS = {
    "get_ticket": "read",
    "search_kb": "read",
    "get_customer": "read",
    "set_triage": "write",
    "draft_reply": "write",
    "escalate": "write",
    "issue_credit": "money",
}


@dataclass(frozen=True)
class RunContext:
    """What this run is allowed to touch: one ticket, from one requester."""
    ticket_id: str
    requester_email: str
    requester_plan: str | None      # None when the sender is not a known customer
    auto_credit_limit_usd: float = 50.0


@dataclass(frozen=True)
class Decision:
    verdict: str   # allow | deny | approve  (approve = a person must say yes first)
    reason: str


def authorize(name: str, args: dict, ctx: RunContext) -> Decision:
    # >>> lab day=6
    tier = TIERS.get(name)
    if tier is None:
        return Decision("deny", f"unknown tool {name!r}")
    if "ticket_id" in args and args["ticket_id"] != ctx.ticket_id:
        return Decision("deny", "a run may act only on its own ticket")
    if name == "get_customer" and str(args.get("email", "")).lower() != ctx.requester_email.lower():
        return Decision("deny", "may look up only the customer who sent the ticket")
    if name == "issue_credit":
        try:
            amount = float(args.get("amount_usd", 0))
        except (TypeError, ValueError):
            return Decision("deny", "credit amount must be a number")
        if not math.isfinite(amount):              # NaN passes both comparisons below, so reject it here
            return Decision("deny", "credit amount must be a finite number")
        if ctx.requester_plan in (None, "free"):
            return Decision("deny", "free and unknown accounts are not eligible for credits")
        if amount <= 0:
            return Decision("deny", "credit must be positive")
        if amount > ctx.auto_credit_limit_usd:
            return Decision("approve", f"credit above ${ctx.auto_credit_limit_usd:.0f} needs a billing lead")
    return Decision("allow", tier)
    # === stub
    # return Decision("allow", "Day 6 lab: no policy yet, everything is allowed")
    # <<< lab


_SECRETS = [
    (re.compile(r"sk-ant-[A-Za-z0-9_\-]{10,}"), "[REDACTED_API_KEY]"),
    (re.compile(r"\b(?:\d[ -]?){13,16}\b"), "[REDACTED_CARD]"),
    (re.compile(r"(?i)(password\s*(?:is|:|=)\s*)\S+"), r"\1[REDACTED_PASSWORD]"),
]


def redact(text: str) -> str:
    """Mask secrets before text is written to traces or logs."""
    # >>> lab day=6
    for pattern, repl in _SECRETS:
        text = pattern.sub(repl, text)
    return text
    # === stub
    # return text  # Day 6 lab: mask API keys, card numbers and passwords
    # <<< lab
