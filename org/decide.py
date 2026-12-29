"""Day 1: one agent or a team? Measure what a team costs, then decide with stated rules.

    python -m org.decide          # the same research question, answered by one agent and by a lead with three workers

What the sources say (dated; the course has the details):
- Start with the simplest thing that works, and add complexity only when it pays. A *workflow* runs LLM calls through
  code paths you wrote; an *agent* directs its own steps. Orchestrator-workers fits tasks whose subtasks you can't
  predict in advance (Anthropic, "Building effective agents", December 2024).
- Anthropic's research system (June 2025): a lead with parallel workers beat a single agent by 90.2% on their internal
  research eval, and in their data agents use about 4x the tokens of a chat and multi-agent systems about 15x. They
  say it suits broad, parallel research, and not domains where every agent needs the same context or many
  dependencies, which includes most coding.
- Cognition (June 2025): actions carry implicit decisions, and parallel workers that can't see each other's decisions
  make conflicting ones. Prefer one thread for tightly coupled work.

`choose` turns that into explicit, testable rules. The thresholds are this lab's, stated here so you can argue with them.
"""
from __future__ import annotations

from dataclasses import dataclass, field

TEAM_TOKEN_MULTIPLE = 15    # Anthropic, June 2025: multi-agent systems used about 15x the tokens of a chat
AGENT_TOKEN_MULTIPLE = 4    # ... and single agents about 4x
MIN_PARALLEL_SUBTASKS = 2   # a team needs at least two pieces of work that can run at once


@dataclass
class TaskProfile:
    name: str
    subtasks: int              # independent pieces of work you can see up front (or expect the lead to find)
    predictable: bool          # can you write the steps down before you start?
    coupled: bool              # do the pieces share decisions (one design, one codebase, one voice)?
    context_tokens: int        # what one agent would need to hold to do it all
    value_usd: float           # what a good answer is worth
    chat_cost_usd: float       # what one plain chat answer costs in tokens
    context_limit: int = 200_000


@dataclass
class Choice:
    kind: str                  # "single", "workflow" or "team"
    reasons: list[str] = field(default_factory=list)


def total_tokens(usage: dict) -> int:
    """Every token a call was billed for: input (fresh, cache writes and cache reads) and output."""
    return sum(int(usage.get(k, 0) or 0) for k in
               ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens"))


def tokens_by_agent(runs: dict[str, list]) -> dict[str, int]:
    """Total tokens per agent. `runs` maps an agent's name to its harness Results (each has `.usage`), because one
    agent may run several times (a worker per subtask)."""
    # >>> lab org=1
    return {name: sum(total_tokens(r.usage) for r in results) for name, results in runs.items()}
    # === stub
    # raise NotImplementedError("Day 1 lab: add up every Result's usage per agent, cache reads and writes included")
    # <<< lab


def token_multiple(single: int, team: dict[str, int]) -> float:
    """How many times the single agent's tokens the whole team used, to one decimal place."""
    # >>> lab org=1
    if single <= 0:
        raise ValueError("the single-agent run used no tokens")
    return round(sum(team.values()) / single, 1)
    # === stub
    # raise NotImplementedError("Day 1 lab: the team's total over the single agent's, to one decimal place")
    # <<< lab


def choose(p: TaskProfile) -> Choice:
    """single, workflow or team, with the reasons. In order: coupled or unsplittable work stays with one agent;
    predictable steps become a workflow; a team must be worth TEAM_TOKEN_MULTIPLE chats; otherwise a team."""
    # >>> lab org=1
    reasons: list[str] = []
    overflow = p.context_tokens > p.context_limit
    if p.coupled:
        reasons.append("the pieces share decisions, so parallel workers would make conflicting ones: keep one thread")
        if overflow:
            reasons.append("the context overflows: compress the history instead of splitting the work")
        return Choice("single", reasons)
    if p.subtasks < MIN_PARALLEL_SUBTASKS:
        return Choice("single", [f"fewer than {MIN_PARALLEL_SUBTASKS} pieces of work to run in parallel"])
    if p.predictable:
        return Choice("workflow", ["the steps are known in advance: write them as code paths, not agent decisions"])
    if p.value_usd < TEAM_TOKEN_MULTIPLE * p.chat_cost_usd:
        return Choice("single", [f"a team costs about {TEAM_TOKEN_MULTIPLE}x a chat, more than the answer is worth"])
    reasons.append(f"{p.subtasks} independent pieces that can run in parallel")
    reasons.append(f"worth more than {TEAM_TOKEN_MULTIPLE}x a chat's tokens")
    if overflow:
        reasons.append("more than one context window of material: each worker reads its own share")
    return Choice("team", reasons)
    # === stub
    # return Choice("team", ["every task gets a team"])   # Day 1 lab: decide with the rules in the docstring
    # <<< lab


# ---- the demo: one question, one agent versus a lead and three workers -------------------------------------------

QUESTIONS = ["How do I fix E-SYNC-409 conflicting edits?", "What counts as an outage?", "How do service credits work?"]


def demo() -> dict:
    """Answer three help-centre questions with one agent, then with three workers and a lead, on the stand-ins.
    Returns the tokens per agent and the multiple."""
    from harness.loop import Harness
    from .standin import StandIn
    from .world import World

    world = World()
    brief = "\n".join(f"Question: {q}" for q in QUESTIONS)
    single = Harness(StandIn("generalist"), world.registry({"search_kb"}), system="You answer help-centre questions.").run(brief)
    workers = [Harness(StandIn("researcher"), world.registry({"search_kb"}, role="researcher"),
                       system="You are a researcher. Answer only your question.").run(f"Question: {q}") for q in QUESTIONS]
    lead = Harness(StandIn("lead"), system="You are the lead. Combine your workers' findings.").run(
        "\n\n".join(w.final_text for w in workers))
    team = tokens_by_agent({"researcher": workers, "lead": [lead]})
    one = tokens_by_agent({"generalist": [single]})["generalist"]
    return {"single": one, "team": team, "multiple": token_multiple(one, team)}


if __name__ == "__main__":
    out = demo()
    print(f"one agent: {out['single']} tokens")
    for name, n in out["team"].items():
        print(f"team {name}: {n} tokens")
    print(f"the team used {out['multiple']}x the single agent's tokens on these stand-ins "
          f"(Anthropic measured about {TEAM_TOKEN_MULTIPLE}x a chat for its research system)")
