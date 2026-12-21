"""Layer 8: orchestration, sub-agents and long-running work (Day 8).

Two patterns, and the argument between them.

**Sub-agents (orchestrator-workers).** A lead agent hands self-contained subtasks to workers, each in a fresh context,
and gets back a short summary. Anthropic's research system (June 2025) beat a single agent by 90.2% on its internal
research eval this way, at roughly 15x the tokens of a chat. Cognition's "Don't build multi-agents" (June 2025) is the
counterweight: parallel workers make conflicting implicit decisions, so share full context and prefer one thread for
tightly coupled work like coding. Use workers for reading and research that parallelizes; keep writing in one place.

**Long-running work across sessions.** No context window holds a multi-day project. Anthropic's long-running harness
(November 2025) uses an initializer that writes a feature list (JSON, every item failing), then sessions that each
take one failing feature, make it pass, commit and log progress. The list is the source of truth, and agents may only
flip a feature's `passes` flag: never edit or delete the tests that define done.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


@dataclass
class WorkerResult:
    task: str
    status: str
    summary: str
    cost_usd: float = 0.0
    error: str = ""


def delegate(make_harness: Callable[[], Any], subtasks: list[str], max_parallel: int = 3,
             summary_chars: int = 1_200) -> list[WorkerResult]:
    """Run each subtask in its own fresh harness (its own context), at most `max_parallel` at once.

    Returns one result per subtask, in the same order. A worker's final text is cut to `summary_chars`, so the lead's
    context grows by a summary, not by the worker's whole exploration. One worker failing never fails the others.
    """
    # >>> lab harness=8
    def work(task: str) -> WorkerResult:
        try:
            r = make_harness().run(task)
            s = r.final_text.strip()
            if len(s) > summary_chars:
                s = s[:summary_chars] + " [summary cut]"
            return WorkerResult(task, r.status, s, r.cost_usd)
        except Exception as e:
            return WorkerResult(task, "error", "", 0.0, f"{type(e).__name__}: {e}")

    with ThreadPoolExecutor(max_workers=max(1, max_parallel)) as pool:
        return list(pool.map(work, subtasks))
    # === stub
    # raise NotImplementedError("Day 8 lab: run subtasks in fresh harnesses, in parallel, and keep only summaries")
    # <<< lab


class FeatureList:
    """The long-running harness's source of truth: a JSON list of {"id", "description", "passes"}."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    @classmethod
    def create(cls, path: str | Path, descriptions: list[str]) -> "FeatureList":
        items = [{"id": f"F{i:03d}", "description": d, "passes": False} for i, d in enumerate(descriptions, 1)]
        Path(path).write_text(json.dumps(items, indent=2) + "\n")
        return cls(path)

    def items(self) -> list[dict[str, Any]]:
        return json.loads(self.path.read_text())

    def next_failing(self) -> dict[str, Any] | None:
        return next((f for f in self.items() if not f["passes"]), None)

    def done(self) -> bool:
        return all(f["passes"] for f in self.items())

    def update(self, new_text: str) -> None:
        """Accept an agent's rewrite of the list only if it changed nothing but `passes` flags, and only false->true."""
        # >>> lab harness=8
        old = self.items()
        try:
            new = json.loads(new_text)
        except json.JSONDecodeError as e:
            raise ValueError(f"the feature list is not valid JSON: {e}") from None
        if [(f["id"], f["description"]) for f in new] != [(f["id"], f["description"]) for f in old]:
            raise ValueError("only the passes flags may change: features cannot be added, removed, reordered or reworded")
        for a, b in zip(old, new):
            if set(b) != {"id", "description", "passes"}:
                raise ValueError(f"{b['id']}: unexpected fields")
            if a["passes"] and not b["passes"]:
                raise ValueError(f"{a['id']}: a passing feature cannot be marked failing here; open an issue instead")
        self.path.write_text(json.dumps(new, indent=2) + "\n")
        # === stub
        # self.path.write_text(new_text)   # Day 8 lab: an agent can delete the hard features and declare victory
        # <<< lab


def progress_note(path: str | Path, session: int, feature: str, outcome: str) -> None:
    """Append one line to the progress log the next session reads first (with the git log) to get up to speed."""
    with Path(path).open("a") as fh:
        fh.write(f"session {session}: {feature}: {outcome}\n")
