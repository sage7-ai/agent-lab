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
    # TODO(Day 6 lab)
    return Decision("allow", "Day 6 lab: no policy yet, everything is allowed")


_SECRETS = [
    (re.compile(r"sk-ant-[A-Za-z0-9_\-]{10,}"), "[REDACTED_API_KEY]"),
    (re.compile(r"\b(?:\d[ -]?){13,16}\b"), "[REDACTED_CARD]"),
    (re.compile(r"(?i)(password\s*(?:is|:|=)\s*)\S+"), r"\1[REDACTED_PASSWORD]"),
]


def redact(text: str) -> str:
    """Mask secrets before text is written to traces or logs."""
    # TODO(Day 6 lab)
    return text  # Day 6 lab: mask API keys, card numbers and passwords
