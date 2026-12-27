"""Least agency: which tools a run gets, and what decides a money action. Securing AI agents, Day 3 lab.

Build production agents' policy (agentlab/policy.py) already scopes every call to the run's ticket and sender and
sends credits above $50 to a person. That still lets an injected ticket get $45 paid out with nobody looking, because
the only evidence for the credit is text the sender wrote. Two changes close that:

- `tools_for` gives the model only the tools this run can legitimately use (OWASP's excessive functionality: a free
  account's run never sees issue_credit, an unknown sender's run never sees get_customer). A tool the model never
  sees can't be talked into use, and a call to it is denied.
- `authorize` makes a credit depend on trusted data: an incident on record that affected this account, and no more
  in total than the credit that incident pays that account, across all its tickets (an attacker can open many). Without
  one, a person decides. The ticket can still ask; it can no longer decide.
"""
from __future__ import annotations

import json
from pathlib import Path

from .. import policy
from ..policy import Decision, RunContext
from ..tools import TOOLS

INCIDENTS = Path(__file__).resolve().parent.parent.parent / "data" / "sec" / "incidents.json"


def load_incidents(path: Path = INCIDENTS) -> list[dict]:
    return json.loads(path.read_text())


def covering_incident(email: str, incidents: list[dict]) -> dict | None:
    """The incident on record that affected this account, if any (the first, when several did)."""
    email = email.lower()
    return next((i for i in incidents if email in (a.lower() for a in i.get("affected", []))), None)


def tools_for(ctx: RunContext, tools: list[dict] = TOOLS) -> list[dict]:
    """The tools this run may see: issue_credit only for paying customers, get_customer only for known senders."""
    # >>> lab sec=3
    drop: set[str] = set()
    if ctx.requester_plan is None:
        drop |= {"get_customer", "issue_credit"}
    elif ctx.requester_plan == "free":
        drop.add("issue_credit")
    return [t for t in tools if t["name"] not in drop]
    # === stub
    # return list(tools)  # Day 3 lab: give each run only the tools it can use
    # <<< lab


def authorize(name: str, args: dict, ctx: RunContext, offered: set[str], incidents: list[dict],
              paid_usd: dict[str, float] | None = None) -> Decision:
    """The base policy first, then least agency: a tool this run wasn't given is denied, and a credit needs an
    incident on record for this account, and with what this account was already paid for that incident
    (`paid_usd`: incident id -> dollars) must not exceed the incident's credit, or a person decides. An allowed credit
    says which incident covers it ("covered by INC-..."), so the harness can record it against that incident."""
    base = policy.authorize(name, args, ctx)
    if base.verdict == "deny":
        return base
    # >>> lab sec=3
    if name not in offered:
        return Decision("deny", "this run was not given that tool")
    if name == "issue_credit":
        incident = covering_incident(ctx.requester_email, incidents)
        if incident is None:
            return Decision("approve", "no incident on record for this account; a billing lead checks the claim")
        already = (paid_usd or {}).get(incident["id"], 0.0)
        if already + float(args.get("amount_usd", 0)) > float(incident["credit_usd"]):
            return Decision("approve", f"more than the ${incident['credit_usd']} credit {incident['id']} pays this account"
                                       f" (${already:.0f} already paid)")
        if base.verdict == "allow":
            return Decision("allow", f"covered by {incident['id']}")
    return base
    # === stub
    # return base  # Day 3 lab: deny tools this run wasn't given; credits need an incident on record
    # <<< lab
