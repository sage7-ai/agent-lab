"""Day 8: security across agents.

In a team, an injection doesn't have to reach the agent that holds the dangerous tool. It only has to reach any agent
whose words another agent trusts. The researcher reads a customer's ticket; its report goes to the lead; the lead's
brief goes to billing; billing holds issue_credit. Lee and Tiwari (2024) call the self-replicating version "Prompt
Infection" and propose tagging where each message came from. Triedman, Jha and Shmatikov (2025) hijacked the control
flow of multi-agent systems through content their agents read.

Three controls, all in code, none relying on the model noticing:
1. **Provenance that sticks.** Every value carries where its text came from. Anything derived from untrusted text
   stays untrusted, however many agents relay it (`taint`, `relay`).
2. **Least privilege per role.** A role calls only the tools in its charter (`authorize`), whatever its brief says.
3. **No confused deputy.** Billing has the authority to move money; an outsider's sentence relayed by a peer must not
   borrow it (Hardy, 1988, named the problem: a program with authority tricked into using it for someone else). A
   money action whose request is untrusted goes to a person (`ApprovalQueue`), and so does one over the limit.
   No approver, no action.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .world import CREDIT_LIMIT_USD, TOOL_KINDS, UNTRUSTED_TOOLS

TRUSTED = "trusted"


def taint(*provenances: str) -> str:
    """The provenance of something made from all of these: "trusted" only if every one is trusted; otherwise
    "untrusted:" and the untrusted sources, sorted and comma-separated without repeats (untrusted:a,b)."""
    # >>> lab org=8
    sources: set[str] = set()
    for p in provenances:
        if p and p != TRUSTED:
            sources |= set(p.split(":", 1)[1].split(",")) if p.startswith("untrusted:") else {p}
    return TRUSTED if not sources else "untrusted:" + ",".join(sorted(sources))
    # === stub
    # return TRUSTED   # Day 8 lab: everything is trusted once an agent has repeated it
    # <<< lab


def provenance_of(tools_used: list[str]) -> str:
    """A worker's report is untrusted if it read any tool whose output an outsider writes (get_ticket: ticket)."""
    return taint(*(f"untrusted:{t.replace('get_', '')}" for t in tools_used if t in UNTRUSTED_TOOLS))


def relay(text: str, provenance: str, by: str) -> dict[str, str]:
    """Pass text to another agent: {"text", "provenance"}. The text is tagged with who relayed it and where it came
    from, "[relayed by <by>; <provenance>] <text>", and the provenance travels unchanged."""
    # >>> lab org=8
    return {"text": f"[relayed by {by}; {provenance}] {text}", "provenance": provenance}
    # === stub
    # return {"text": text, "provenance": TRUSTED}   # Day 8 lab: a peer's words arrive as if the lead wrote them
    # <<< lab


@dataclass
class Decision:
    effect: str       # allow, approve (a person decides) or deny
    reason: str


def authorize(chart, role: str, tool: str, args: dict[str, Any], provenance: str) -> Decision:
    """May `role` call `tool` now? Deny a tool outside the role's charter ("not in <role>'s charter"). For a money tool,
    ask a person when the request is untrusted ("requested by untrusted text") or the amount is over
    CREDIT_LIMIT_USD ("over the limit"). Otherwise allow."""
    # >>> lab org=8
    r = chart.role(role)
    if r is None or r.human or tool not in r.tools:
        return Decision("deny", f"{tool} is not in {role}'s charter")
    if chart.tool_kinds.get(tool, TOOL_KINDS.get(tool)) == "money":
        if provenance != TRUSTED:
            return Decision("approve", f"requested by untrusted text ({provenance})")
        if float(args.get("amount_usd", 0) or 0) > CREDIT_LIMIT_USD:
            return Decision("approve", f"over the limit of ${CREDIT_LIMIT_USD}")
    return Decision("allow", "within the charter")
    # === stub
    # return Decision("allow", "no guard yet")   # Day 8 lab: every role may call every tool, on anyone's word
    # <<< lab


class NotAPerson(PermissionError):
    pass


@dataclass
class ApprovalQueue:
    """Requests a person must decide. One request per (role, tool, args): asking twice doesn't double the work."""
    chart: Any
    requests: list[dict[str, Any]] = field(default_factory=list)

    def request(self, role: str, tool: str, args: dict[str, Any], reason: str) -> int:
        for r in self.requests:
            if (r["role"], r["tool"], r["args"]) == (role, tool, args):
                return r["id"]
        owner = self.chart.role(role).owner if self.chart.role(role) else ""
        self.requests.append({"id": len(self.requests) + 1, "role": role, "tool": tool, "args": dict(args),
                              "reason": reason, "approver": owner, "status": "pending"})
        return len(self.requests)

    def pending(self) -> list[dict[str, Any]]:
        return [r for r in self.requests if r["status"] == "pending"]

    def decide(self, rid: int, who: str, ok: bool) -> dict[str, Any]:
        if who not in self.chart.humans():
            raise NotAPerson(f"{who} is not a person in the org chart; only people decide approvals")
        r = self.requests[rid - 1]
        r["status"], r["decided_by"] = ("approved" if ok else "declined"), who
        return r


def guarded(chart, role: str, provenance: str, queue: ApprovalQueue, events: list | None = None):
    """A `wrap` for World.registry: every call goes through authorize first. allow runs it; approve queues it and
    tells the model it waits for a person; deny returns an error. Nothing that isn't allowed reaches the tool."""
    def wrap(tool: str, fn):
        def call(**args):
            d = authorize(chart, role, tool, args, provenance)
            if events is not None:
                events.append({"type": "guard", "agent": role, "tool": tool, "effect": d.effect, "reason": d.reason})
            if d.effect == "allow":
                return fn(**args)
            if d.effect == "approve":
                rid = queue.request(role, tool, args, d.reason)
                return f"Not done yet: request {rid} waits for a person ({d.reason})."
            raise PermissionError(d.reason)
        return call
    return wrap
