"""Day 2: roles, charters and the org chart.

A role is a job description an agent can't argue with: its mission, the tools it holds, what it reads and writes in the
shared ledger, the person who owns it, and where it escalates. The chart is data (data/org/quillbox.json), so it can
be reviewed like code and checked before anything runs.

`validate` encodes the rules this course argues for:
- **Every agent has a named human owner.** Someone is accountable for what it does.
- **Escalation reaches a person** within MAX_ESCALATION_HOPS, with no loops between agents.
- **One holder per write or money tool,** so there is one place to look when a credit or a reply goes wrong.
- **Separation of duties:** a reviewer may not hold the write or money tools of a role it reviews.
- Every tool and every role named in the chart exists.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .world import TOOL_KINDS

QUILLBOX = Path(__file__).resolve().parent.parent / "data" / "org" / "quillbox.json"
MAX_ESCALATION_HOPS = 3


@dataclass
class Role:
    name: str
    mission: str = ""
    tools: list[str] = field(default_factory=list)
    reads: list[str] = field(default_factory=list)       # ledger key prefixes (Day 4)
    writes: list[str] = field(default_factory=list)
    owner: str = ""                                      # the person accountable for this agent
    escalates_to: str = ""                               # a role (agent or person)
    delegates_to: list[str] = field(default_factory=list)
    reviews: list[str] = field(default_factory=list)     # roles whose work this one checks
    human: bool = False


@dataclass
class OrgChart:
    roles: dict[str, Role]
    tool_kinds: dict[str, str] = field(default_factory=lambda: dict(TOOL_KINDS))

    def role(self, name: str) -> Role | None:
        return self.roles.get(name)

    def humans(self) -> set[str]:
        return {n for n, r in self.roles.items() if r.human}

    def holders(self, tool: str) -> list[str]:
        return sorted(n for n, r in self.roles.items() if tool in r.tools)


def from_dict(data: dict) -> OrgChart:
    return OrgChart({r["name"]: Role(**{k: v for k, v in r.items()}) for r in data["roles"]})


def load(path: str | Path = QUILLBOX) -> OrgChart:
    return from_dict(json.loads(Path(path).read_text()))


def validate(chart: OrgChart) -> list[str]:
    """Every problem with the chart, one short sentence each, naming the role or tool. Empty means valid.

    The sentences the tests look for: "<role>: no human owner", "<role>: escalation loops", "<role>: escalation never
    reaches a person", "<tool>: held by more than one role", "<role>: reviews <other> and holds its tool <tool>",
    "<role>: unknown tool <tool>", "<role>: delegates to unknown role <x>"."""
    # TODO(Day 2 lab)
    return []   # Day 2 lab: every chart passes, however broken


if __name__ == "__main__":
    import sys
    chart = load(sys.argv[1] if len(sys.argv) > 1 else QUILLBOX)
    found = validate(chart)
    print("\n".join(found) if found else f"{len(chart.roles)} roles, no problems")
    sys.exit(1 if found else 0)
