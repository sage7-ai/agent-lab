"""Layer 7: tracing and evals (Day 7).

You cannot improve a harness you cannot see. LangChain moved its coding agent from 52.8 to 66.5 on Terminal-Bench 2.0
with the model held fixed (February 2026), and the method was reading traces at scale and fixing what they showed.

**Tracing.** One span per agent run, per model call and per tool call, nested, with OpenTelemetry's GenAI attribute
names (`gen_ai.operation.name` = invoke_agent, chat or execute_tool; `gen_ai.tool.name`; `gen_ai.usage.*`). Those
conventions are still marked Development in OpenTelemetry, so pin the version you emit. Using standard names means
any OTel backend can read your traces; this module writes JSONL so the lab needs no backend at all.

**Evals.** Run each task several times and grade the outcome (the files, the database, the state), not the transcript.
Report pass@1 and pass^k: pass^k, from tau-bench (2024), is the share of tasks that pass on all k trials, which is what
a user who runs the agent every day experiences. An agent at 75% per trial passes all of 3 trials about 42% of the time.
"""
from __future__ import annotations

import json
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable


@dataclass
class Span:
    name: str
    span_id: int
    parent_id: int | None
    attrs: dict[str, Any] = field(default_factory=dict)
    start: float = 0.0
    end: float | None = None
    status: str = "ok"


class Tracer:
    def __init__(self) -> None:
        self.spans: list[Span] = []
        self._stack: list[Span] = []

    @contextmanager
    def span(self, name: str, attrs: dict[str, Any] | None = None):
        """Open a span as a child of the current one; close it on exit, marking it as an error if the block raised."""
        # >>> lab harness=7
        s = Span(name, len(self.spans) + 1, self._stack[-1].span_id if self._stack else None, dict(attrs or {}),
                 time.time())
        self.spans.append(s)
        self._stack.append(s)
        try:
            yield s
        except BaseException as e:
            s.status = "error"
            s.attrs.setdefault("error.type", type(e).__name__)
            raise
        finally:
            s.end = time.time()
            self._stack.pop()
        # === stub
        # yield Span(name, 0, None, dict(attrs or {}))   # Day 7 lab: nothing is recorded, nothing is linked
        # <<< lab

    def children(self, span: Span) -> list[Span]:
        return [s for s in self.spans if s.parent_id == span.span_id]

    def export(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as fh:
            for s in self.spans:
                fh.write(json.dumps({"name": s.name, "span_id": s.span_id, "parent_id": s.parent_id, "status": s.status,
                                     "duration_ms": round(((s.end or s.start) - s.start) * 1000, 3),
                                     "attributes": s.attrs}, default=str) + "\n")
        return path


def pass_hat_k(trials: list[bool]) -> bool:
    """A task passes pass^k only if every one of its k trials passed."""
    return bool(trials) and all(trials)


@dataclass
class EvalTask:
    id: str
    prompt: str
    grade: Callable[[Any], bool]       # gets the run's result (and whatever state make_run exposes) and checks the outcome


def run_suite(make_run: Callable[[EvalTask, int], Any], tasks: list[EvalTask], trials: int = 3) -> dict[str, Any]:
    """Run every task `trials` times with a fresh harness each time, grade each outcome, and summarise.

    make_run(task, trial) builds a fresh harness and environment, runs the task, and returns what grade() needs.
    A run that raises counts as a failed trial (and is recorded), it does not stop the suite.
    """
    # >>> lab harness=7
    per_task: dict[str, list[bool]] = {}
    errors: list[str] = []
    for task in tasks:
        outcomes = []
        for trial in range(trials):
            try:
                outcomes.append(bool(task.grade(make_run(task, trial))))
            except Exception as e:
                outcomes.append(False)
                errors.append(f"{task.id} trial {trial}: {type(e).__name__}: {e}")
        per_task[task.id] = outcomes
    n = len(tasks) or 1
    first = sum(sum(o) / len(o) for o in per_task.values() if o) / n   # mean per-trial success: pass@1
    every = sum(pass_hat_k(o) for o in per_task.values()) / n
    return {"tasks": len(tasks), "trials": trials, "pass@1": round(first, 4), f"pass^{trials}": round(every, 4),
            "per_task": per_task, "errors": errors}
    # === stub
    # raise NotImplementedError("Day 7 lab: run each task several times and report pass@1 and pass^k")
    # <<< lab
