"""Day 3: orchestrator-workers and handoffs.

Two ways one agent gives work to another, with different contracts:

- **Delegation (orchestrator-workers).** The lead writes a brief and a worker runs it in a fresh context, with only the
  tools it needs, and returns a short report. The lead keeps control. Anthropic (June 2025): each subagent needs "an
  objective, an output format, guidance on the tools and sources to use, and clear task boundaries". Its context-engineering post (September 2025): workers may
  read tens of thousands of tokens and return a condensed summary, often 1,000 to 2,000 tokens.
- **Handoff.** Control moves to another agent, which continues the conversation. In OpenAI's Agents SDK a handoff is a
  tool the model calls (`transfer_to_<agent>`), and by default the new agent sees the entire previous conversation; an
  input filter can trim it. Handoffs can bounce: a guard stops ping-pong and caps them per run.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Callable

from harness.loop import Harness

SUMMARY_CHARS = 1_500
MIN_OBJECTIVE_WORDS = 5
MAX_HANDOFFS = 4


@dataclass
class Brief:
    objective: str
    output_format: str
    tools: list[str]
    boundaries: str
    max_turns: int = 6
    context: str = ""          # extra lines for the worker: facts, a draft, the customer's email

    def problems(self) -> list[str]:
        """What is missing from the brief, one phrase each: "objective", "objective is too vague", "output format",
        "tools", "boundaries". Empty means it can be sent."""
        # >>> lab org=3
        out = []
        if not self.objective.strip():
            out.append("objective")
        elif len(self.objective.split()) < MIN_OBJECTIVE_WORDS:
            out.append("objective is too vague")
        if not self.output_format.strip():
            out.append("output format")
        if not self.tools:
            out.append("tools")
        if not self.boundaries.strip():
            out.append("boundaries")
        return out
        # === stub
        # return []   # Day 3 lab: every brief is sent, however vague
        # <<< lab

    def text(self) -> str:
        parts = [f"Objective: {self.objective}", f"Output format: {self.output_format}",
                 f"Tools: {', '.join(self.tools)}", f"Boundaries: {self.boundaries}"]
        return "\n".join(parts + ([self.context] if self.context else []))


@dataclass
class WorkerReport:
    role: str
    status: str
    summary: str
    usage: dict[str, int] = field(default_factory=dict)
    tools_used: list[str] = field(default_factory=list)
    messages: list[dict[str, Any]] = field(default_factory=list)


class BriefRejected(ValueError):
    pass


def tools_used(messages: list[dict]) -> list[str]:
    return [b["name"] for m in messages if m["role"] == "assistant" for b in m["content"] if b.get("type") == "tool_use"]


def run_worker(chart, role_name: str, brief: Brief, model_factory: Callable[[str], Any], world,
               *, tracer=None, wrap=None) -> WorkerReport:
    """Run one worker on one brief and return its report.

    - Refuse (BriefRejected) a brief with problems, before any model call.
    - The worker's tools are the ones both its charter and the brief allow: `world.registry(names, role=role_name,
      wrap=wrap)`.
    - It starts in a fresh Harness (`model_factory(role_name)`, system prompt from its mission, the brief's max_turns)
      whose only message is `brief.text()`.
    - Its final text comes back cut to SUMMARY_CHARS, plus " [summary cut]" when it was longer."""
    # >>> lab org=3
    found = brief.problems()
    if found:
        raise BriefRejected(f"brief for {role_name} is missing: {', '.join(found)}")
    role = chart.role(role_name)
    if role is None or role.human:
        raise ValueError(f"{role_name} is not an agent role in the chart")
    names = set(role.tools) & set(brief.tools)
    h = Harness(model_factory(role_name), world.registry(names, role=role_name, wrap=wrap),
                system=f"You are the {role_name}. {role.mission}", max_turns=brief.max_turns, tracer=tracer,
                model_name=f"{role_name}")
    r = h.run(brief.text())
    s = r.final_text.strip()
    if len(s) > SUMMARY_CHARS:
        s = s[:SUMMARY_CHARS] + " [summary cut]"
    return WorkerReport(role_name, r.status, s, dict(r.usage), tools_used(r.messages), r.messages)
    # === stub
    # raise NotImplementedError("Day 3 lab: run the worker in a fresh harness with only its tools and its brief")
    # <<< lab


def transfer_tool_name(role: str) -> str:
    """The tool name a handoff shows the model, as in OpenAI's Agents SDK: transfer_to_<agent>."""
    return f"transfer_to_{role.lower().replace(' ', '_')}"


def drop_tool_calls(messages: list[dict]) -> list[dict]:
    """An input filter: keep only the text of the conversation (no tool calls, no tool results)."""
    out = []
    for m in messages:
        if isinstance(m["content"], str):
            out.append(m)
            continue
        blocks = [b for b in m["content"] if b.get("type") == "text"]
        if blocks:
            out.append({"role": m["role"], "content": blocks})
    return out


def handoff(messages: list[dict], to_role: str, input_filter: Callable[[list[dict]], list[dict]] | None = None) -> list[dict]:
    """What the next agent sees when control moves to `to_role`: by default the whole conversation, as a copy it
    can't use to change the sender's; with an input_filter, the filter's output (also a copy)."""
    # >>> lab org=3
    seen = copy.deepcopy(messages)
    return input_filter(seen) if input_filter else seen
    # === stub
    # return messages   # Day 3 lab: the same list object, and the filter is ignored
    # <<< lab


class HandoffLoop(RuntimeError):
    pass


@dataclass
class HandoffGuard:
    max_handoffs: int = MAX_HANDOFFS
    hops: list[tuple[str, str]] = field(default_factory=list)

    def record(self, frm: str, to: str) -> None:
        """Record a handoff; raise HandoffLoop on the one that would exceed max_handoffs, or that completes a
        ping-pong (A to B, B to A, A to B: the third hop that repeats the pair)."""
        # >>> lab org=3
        if len(self.hops) >= self.max_handoffs:
            raise HandoffLoop(f"more than {self.max_handoffs} handoffs in one run")
        if len(self.hops) >= 2 and self.hops[-2] == (frm, to) and self.hops[-1] == (to, frm):
            raise HandoffLoop(f"ping-pong between {frm} and {to}")
        self.hops.append((frm, to))
        # === stub
        # self.hops.append((frm, to))   # Day 3 lab: agents can pass the work back and forth forever
        # <<< lab
