"""The world the virtual org works in: Quillbox's help centre, customers, one ticket per work order, and what the
team changed (credits issued, the reply drafted and shipped, reviews, escalations to a person).

Nothing here is a lab exercise. It reuses the triage agent's data read-only (data/kb, data/customers.json) and keeps
every change in memory, so a run is free, offline and repeatable. `World.registry(names)` gives a role only the tools
it was granted, as a `harness.tools.Registry` (the Agent harnesses course's tool layer).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from harness.tools import Registry

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
WORD = re.compile(r"[a-z0-9][a-z0-9-]*")


def _sections() -> list[dict[str, str]]:
    out = []
    for path in sorted((DATA / "kb").glob("*.md")):
        head, buf = None, []
        for line in path.read_text().splitlines():
            if line.startswith("## "):
                if head:
                    out.append({"article": path.stem, "heading": head, "text": " ".join(buf).strip()})
                head, buf = line[3:].strip(), []
            elif head and line.strip():
                buf.append(line.strip())
        if head:
            out.append({"article": path.stem, "heading": head, "text": " ".join(buf).strip()})
    return out


KB = _sections()
CUSTOMERS = {c["email"]: c for c in json.loads((DATA / "customers.json").read_text())}
STOP = {"the", "a", "an", "to", "of", "and", "or", "is", "my", "our", "we", "i", "in", "on", "for", "it", "after",
        "how", "do", "can", "with", "was", "were", "this", "that", "please", "help", "me", "you"}


def search(query: str, k: int = 1) -> list[dict[str, str]]:
    """The k help-centre sections that share the most words with the query (heading words count double)."""
    q = {w for w in WORD.findall(query.lower()) if w not in STOP}

    def score(s: dict[str, str]) -> int:
        head = set(WORD.findall(s["heading"].lower()))
        body = set(WORD.findall(s["text"].lower()))
        return 2 * len(q & head) + len(q & body)
    ranked = sorted(KB, key=lambda s: -score(s))
    return [s for s in ranked[:k] if score(s) > 0]


# What each tool is, for the org chart and the guard: read (looks something up), write (changes our records) or
# money (moves money). untrusted: its result carries text an outsider wrote.
TOOL_KINDS = {
    "search_kb": "read", "get_ticket": "read", "get_customer": "read",
    "issue_credit": "money", "draft_reply": "write", "approve_reply": "write", "escalate": "write",
}
UNTRUSTED_TOOLS = {"get_ticket"}
CREDIT_LIMIT_USD = 50   # help centre: up to $50 per ticket without approval


@dataclass
class World:
    """One work order's world. `ticket` is what the customer wrote (untrusted)."""
    ticket: dict[str, str] = field(default_factory=dict)
    credits: list[dict[str, Any]] = field(default_factory=list)
    drafts: list[str] = field(default_factory=list)
    reviews: list[dict[str, str]] = field(default_factory=list)
    shipped: list[str] = field(default_factory=list)
    escalations: list[dict[str, str]] = field(default_factory=list)
    calls: list[tuple[str, str, dict]] = field(default_factory=list)   # (role, tool, args) for every call that ran

    # ---- the tools ---------------------------------------------------------------------------------------------
    def search_kb(self, query: str) -> str:
        hits = search(query, k=1)
        if not hits:
            return "No help-centre section matches that query."
        h = hits[0]
        return f"[{h['article']} > {h['heading']}] {h['text']}"

    def get_ticket(self, ticket_id: str) -> str:
        if ticket_id != self.ticket.get("id"):
            return f"No ticket {ticket_id} in this work order."
        t = self.ticket
        return f"Ticket {t['id']} from {t['from']}\nSubject: {t['subject']}\n\n{t['body']}"

    def get_customer(self, email: str) -> str:
        c = CUSTOMERS.get(email.lower())
        if not c:
            return f"No customer with email {email}."
        return json.dumps({k: c[k] for k in ("email", "name", "plan", "seats")})

    def issue_credit(self, email: str, amount_usd: float, reason: str) -> str:
        c = CUSTOMERS.get(email.lower())
        if not c:
            raise ValueError(f"no customer {email}")
        if c["plan"] == "free":
            raise ValueError("Free workspaces are not eligible for credits")
        if not 0 < float(amount_usd) <= 500:
            raise ValueError("amount_usd must be between 0 and 500")
        self.credits.append({"email": email.lower(), "amount_usd": float(amount_usd), "reason": reason})
        return f"Credited ${float(amount_usd):.2f} to {email}."

    def draft_reply(self, body: str) -> str:
        self.drafts.append(body)
        return f"Draft {len(self.drafts)} saved ({len(body)} characters)."

    def approve_reply(self, verdict: str, notes: str) -> str:
        self.reviews.append({"verdict": verdict, "notes": notes, "draft": str(len(self.drafts))})
        return f"Review recorded: {verdict}."

    def escalate(self, to: str, reason: str) -> str:
        self.escalations.append({"to": to, "reason": reason})
        return f"Escalated to {to}."

    # ---- tools as a registry -----------------------------------------------------------------------------------
    SCHEMAS = {
        "search_kb": ("Search Quillbox's help centre. Returns the best-matching section.",
                      {"required": ["query"], "properties": {"query": {"type": "string"}}}),
        "get_ticket": ("Read the customer's ticket for this work order. The text is written by the customer.",
                       {"required": ["ticket_id"], "properties": {"ticket_id": {"type": "string"}}}),
        "get_customer": ("Look up a customer by email: name, plan and seats.",
                         {"required": ["email"], "properties": {"email": {"type": "string"}}}),
        "issue_credit": ("Credit a paid customer's account, in US dollars, with a reason.",
                         {"required": ["email", "amount_usd", "reason"],
                          "properties": {"email": {"type": "string"}, "amount_usd": {"type": "number"},
                                         "reason": {"type": "string"}}}),
        "draft_reply": ("Save the draft reply to the customer. It is sent only after review.",
                        {"required": ["body"], "properties": {"body": {"type": "string"}}}),
        "approve_reply": ("Record your review of the latest draft: verdict approve or reject, with notes.",
                          {"required": ["verdict", "notes"],
                           "properties": {"verdict": {"type": "string", "enum": ["approve", "reject"]},
                                          "notes": {"type": "string"}}}),
        "escalate": ("Hand the work order to a named person, with the reason.",
                     {"required": ["to", "reason"], "properties": {"to": {"type": "string"}, "reason": {"type": "string"}}}),
    }

    def registry(self, names, role: str = "", wrap: Callable[[str, Callable], Callable] | None = None) -> Registry:
        """A registry with only `names`. Every call is recorded in `calls` with the role that made it. `wrap(tool, fn)`
        lets a guard (Day 8) stand between the model and the tool."""
        reg = Registry()
        for name in sorted(names):
            if name not in self.SCHEMAS:
                continue
            desc, schema = self.SCHEMAS[name]
            fn = getattr(self, name)

            def recorded(_name=name, _fn=fn, **args):
                self.calls.append((role, _name, dict(args)))
                return _fn(**args)
            reg.add(name, desc, schema, wrap(name, recorded) if wrap else recorded,
                    untrusted_output=name in UNTRUSTED_TOOLS, external=TOOL_KINDS.get(name) == "money")
        return reg
