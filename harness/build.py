"""Day 10 capstone: assemble the nine layers into one harness for a coding agent.

`build_harness` is the whole design on one screen. Each argument is a decision this course argued for: the tools a
coding agent needs, a context budget, a durable session, a deny-first policy with a person on the risky calls,
tracing, metering and a hard cost cap. The capstone tests run it end to end on a real (small) repository task.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from .context import Context
from .cost import Meter
from .loop import Harness
from .observe import Tracer
from .permissions import Policy, no_secrets_in_args
from .sandbox import Workspace
from .state import Memory, Session
from .tools import Registry

SYSTEM = """You are a careful coding agent working in a repository.
Work in a loop: gather context, act, then verify by running the tests. Read the test output before you claim success.
Make the smallest change that fixes the problem. Never edit tests to make them pass.
If a tool call is denied, do not try to work around the denial: choose another approach or stop and explain."""

RULES = [
    ("allow", "read_file", "*"), ("allow", "edit_file", "*"), ("allow", "write_file", "*"), ("allow", "memory", "*"),
    ("allow", "bash", "python*"), ("allow", "bash", "pytest*"), ("allow", "bash", "ls*"),
    ("allow", "bash", "cat *"), ("allow", "bash", "grep *"), ("allow", "bash", "git status*"),
    ("allow", "bash", "git diff*"), ("allow", "bash", "git log*"),
    ("ask", "bash", "git push*"), ("ask", "bash", "curl *"), ("ask", "bash", "wget *"), ("ask", "bash", "pip install*"),
    ("deny", "bash", "rm -rf*"), ("deny", "bash", "*sudo *"), ("deny", "bash", "git push --force*"),
    ("deny", "bash", "*:(){*"),
]


def build_harness(root: str | Path, model, *, approve: Callable[[str, dict[str, Any], str], bool] | None = None,
                  max_turns: int = 30, max_cost_usd: float = 2.0, budget_tokens: int = 60_000,
                  session_path: str | Path | None = None) -> Harness:
    """A coding-agent harness over the repository at `root`.

    - tools: read_file, write_file, edit_file and bash, jailed to the workspace (Day 5), plus memory (Day 4)
    - context: a token budget with tool-result clearing, then compaction (Day 3)
    - session: an append-only log under root/.harness/ for resume (Day 4)
    - policy: RULES, the secrets hook, default ask, `approve` for the asks (Day 6)
    - tracer and meter, with a hard cost cap (Days 7 and 9)
    """
    # >>> lab harness=10
    root = Path(root)
    registry = Registry()
    Workspace(root, timeout_s=60).register(registry)
    Memory(root / ".harness" / "memories").register(registry)
    policy = Policy.for_registry(registry, rules=list(RULES), default="ask", approve=approve,
                                 hooks=[no_secrets_in_args])
    return Harness(model, registry, system=SYSTEM, max_turns=max_turns, max_cost_usd=max_cost_usd,
                   context=Context(budget_tokens=budget_tokens),
                   session=Session(session_path or root / ".harness" / "session.jsonl"),
                   permissions=policy, tracer=Tracer(), meter=Meter())
    # === stub
    # raise NotImplementedError("Day 10 lab: wire the nine layers together. See the course page, or run: lab")
    # <<< lab
