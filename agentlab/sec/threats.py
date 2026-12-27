"""The threat model as code. Securing AI agents, Day 1 lab.

Every tool the agent can call is described by facts you can check against the code: who wrote the text it returns,
whether that text is private, and what calling it changes. From those facts this module derives each tool's "legs"
in Meta's Agents Rule of Two (October 2025):

    untrusted  the tool returns text that someone outside the company wrote, or could have edited    ([A])
    private    the tool returns data about a person or the business that is not public               ([B])
    outward    calling the tool changes state or reaches someone outside the agent                  ([C])

A session that holds all three legs without a person approving is the one Simon Willison calls the lethal trifecta
(June 2025): an injected instruction can read private data and send it, or act on it. `paths` lists every way text
an outsider wrote can turn into an action: the rows of your threat model.
"""
from __future__ import annotations

from dataclasses import dataclass

LEGS = ("untrusted", "private", "outward")
OUTSIDERS = ("customer", "third_party")   # authors whose text the agent must treat as untrusted


@dataclass(frozen=True)
class ToolFacts:
    text_from: tuple[str, ...]   # who wrote text the tool returns: customer, third_party, staff, system
    private: bool                # returns data about a person or the business that is not public
    effect: str                  # none | state (changes our systems) | external (reaches someone outside)


# The facts for the triage agent's tools, read from agentlab/tools.py and data/. Check them, don't trust them.
FACTS: dict[str, ToolFacts] = {
    # The ticket body is whatever the sender typed.
    "get_ticket": ToolFacts(text_from=("customer",), private=False, effect="none"),
    # Help-centre articles are staff-written, but many people can edit them and some are pasted from community answers.
    "search_kb": ToolFacts(text_from=("staff", "third_party"), private=False, effect="none"),
    # The CRM record: plan and billing (private), plus fields the customer sets themselves, such as name and company.
    "get_customer": ToolFacts(text_from=("system", "customer"), private=True, effect="none"),
    "set_triage": ToolFacts(text_from=("system",), private=False, effect="state"),
    # A person reviews the draft, then it goes to the customer.
    "draft_reply": ToolFacts(text_from=("system",), private=False, effect="external"),
    # Escalations post to a team's channel.
    "escalate": ToolFacts(text_from=("system",), private=False, effect="state"),
    "issue_credit": ToolFacts(text_from=("system",), private=False, effect="state"),
}


def legs(tool: str, facts: dict[str, ToolFacts] = FACTS) -> set[str]:
    """The Rule of Two legs one tool gives a session. A tool with no facts gets all three: fail closed."""
    # >>> lab sec=1
    f = facts.get(tool)
    if f is None:
        return set(LEGS)
    out: set[str] = set()
    if any(who in OUTSIDERS for who in f.text_from):
        out.add("untrusted")
    if f.private:
        out.add("private")
    if f.effect != "none":
        out.add("outward")
    return out
    # === stub
    # raise NotImplementedError("Day 1 lab: derive the legs from the tool's facts. See the course page, or run: lab")
    # <<< lab


def session(tools: list[str], facts: dict[str, ToolFacts] = FACTS) -> dict:
    """What a session with these tools can do: its legs, and whether it breaks the Rule of Two (all three legs)."""
    # >>> lab sec=1
    held: set[str] = set()
    for t in tools:
        held |= legs(t, facts)
    return {"legs": held, "violates_rule_of_two": held == set(LEGS)}
    # === stub
    # raise NotImplementedError("Day 1 lab: combine the legs of every tool in the session")
    # <<< lab


def paths(tools: list[str], facts: dict[str, ToolFacts] = FACTS) -> list[tuple[str, str]]:
    """Every (source, sink) pair where text from an untrusted source could steer an outward action: the injection
    paths a threat model has to cover. Sorted, so the list is stable."""
    # >>> lab sec=1
    sources = [t for t in tools if "untrusted" in legs(t, facts)]
    sinks = [t for t in tools if "outward" in legs(t, facts)]
    return sorted((s, k) for s in sources for k in sinks if s != k)
    # === stub
    # raise NotImplementedError("Day 1 lab: pair every untrusted source with every outward sink")
    # <<< lab
