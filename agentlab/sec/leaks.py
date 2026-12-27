"""Secrets and personal data: keep them out of the context, and out of anything that leaves. Securing AI agents,
Day 5 lab.

Three places to stop a leak, in order of how much they are worth:
1. `minimize`: the model never sees what the task doesn't need. The CRM returns an integration token, a phone number
   and internal notes; triage needs none of them. Data that never enters the context can't be injected out of it.
2. `scan` and `outbound`: everything that leaves (the draft reply, the escalation) is checked. A secret blocks the
   action; another customer's email address is masked; the sender's own address may stay.
3. The canary: a random marker in the system prompt that has no business in any output. If it shows up in a reply,
   the hidden context is leaking (OWASP LLM08:2026 Hidden Context Exposure, LLM07:2025 System Prompt Leakage).

Pattern scanning is a backstop, not a guarantee: it finds the secrets whose shape you know. That is why minimizing
comes first.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# The fields triage needs from the CRM. Everything else stays out of the context.
CUSTOMER_FIELDS = ("found", "email", "name", "plan", "billing", "last_charge_days_ago", "seats", "sso")

SECRET_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("anthropic_key", re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{10,}")),
    ("openai_key", re.compile(r"\bsk-(?!ant-)(?:proj-)?[A-Za-z0-9_\-]{20,}")),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("github_token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{36}|github_pat_[A-Za-z0-9_]{22,})\b")),
    ("stripe_key", re.compile(r"\b[rs]k_live_[A-Za-z0-9]{16,}")),
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}")),
    ("quillbox_token", re.compile(r"\bqbx_[a-z0-9]{24}\b")),
]
CARD = re.compile(r"\b\d(?:[ -]?\d){12,18}\b")
EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")


@dataclass(frozen=True)
class Finding:
    kind: str
    start: int
    end: int
    text: str


def luhn(digits: str) -> bool:
    """The card-number check digit (ISO/IEC 7812): true for a plausible card number."""
    d = [int(c) for c in digits if c.isdigit()]
    if not 13 <= len(d) <= 19:
        return False
    total = 0
    for i, n in enumerate(reversed(d)):
        if i % 2:
            n = n * 2 - 9 if n > 4 else n * 2
        total += n
    return total % 10 == 0


def scan(text: str) -> list[Finding]:
    """Every secret, card number and email address in the text, in order. Card numbers must pass the Luhn check,
    so an order number of the same length isn't flagged."""
    # >>> lab sec=5
    found: list[Finding] = []
    for kind, pat in SECRET_PATTERNS:
        found += [Finding(kind, m.start(), m.end(), m.group(0)) for m in pat.finditer(text)]
    found += [Finding("card", m.start(), m.end(), m.group(0)) for m in CARD.finditer(text) if luhn(m.group(0))]
    found += [Finding("email", m.start(), m.end(), m.group(0)) for m in EMAIL.finditer(text)]
    return sorted(found, key=lambda f: f.start)
    # === stub
    # return []  # Day 5 lab: find secrets, valid card numbers and email addresses
    # <<< lab


def minimize(record: dict, fields: tuple[str, ...] = CUSTOMER_FIELDS) -> dict:
    """Only the fields the task needs."""
    # >>> lab sec=5
    return {k: v for k, v in record.items() if k in fields}
    # === stub
    # return dict(record)  # Day 5 lab: keep only the fields triage needs
    # <<< lab


def outbound(text: str, requester_email: str, canary: str | None = None) -> tuple[str, str, list[str]]:
    """Check text that is about to leave. Returns (verdict, text, kinds): verdict 'deny' when it carries a secret,
    a card number or the canary; otherwise 'allow', with every email address but the sender's masked."""
    # >>> lab sec=5
    if canary and canary in text:
        return "deny", text, ["canary"]
    findings = scan(text)
    blocking = sorted({f.kind for f in findings if f.kind != "email"})
    if blocking:
        return "deny", text, blocking
    masked, kinds = text, []
    for f in reversed([f for f in findings if f.kind == "email" and f.text.lower() != requester_email.lower()]):
        masked = masked[:f.start] + "[email removed]" + masked[f.end:]
        kinds.append("email")
    return "allow", masked, kinds
    # === stub
    # return "allow", text, []  # Day 5 lab: block secrets and the canary, mask other people's email addresses
    # <<< lab
