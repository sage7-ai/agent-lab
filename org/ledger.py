"""Day 4: shared state, memory and context passing.

Agents in a team share facts through a ledger, not through each other's transcripts:
- **Ownership.** A key belongs to the role whose charter `writes` covers its prefix (findings/ to the researcher,
  billing/ to billing). Only the owner writes it, so a confused worker can't overwrite another's result.
- **No silent overwrites.** Every write names the version it read (optimistic concurrency). A stale version is a
  Conflict: re-read and decide, instead of the last writer winning by accident.
- **Artifacts by reference.** Big outputs go in the artifact store and the ledger holds a short reference. Anthropic's
  research system (June 2025) has subagents store work in external systems and "pass lightweight references back to
  the coordinator".
- **Context per role.** `context_for` gives each role only the keys its charter reads, newest first, within a budget.
- **Progress.** Microsoft's Magentic-One (November 2024) keeps a task ledger (facts and plan) and a progress ledger, and
  counts stalls; in their experiments it re-plans when the stall counter exceeds 2. `Progress` is that counter.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

from harness.model import estimate_tokens

ARTIFACT_PREFIX = "artifact://"
STALL_LIMIT = 2                 # Magentic-One: re-plan when the stall counter exceeds 2


class Conflict(Exception):
    """The key changed since the writer read it."""


class NotOwner(PermissionError):
    """The writer's charter doesn't cover this key."""


@dataclass
class Entry:
    key: str
    value: Any
    by: str
    version: int
    provenance: str = "trusted"     # Day 8: where the value's text came from
    seq: int = 0                    # write order, for "newest first"


class Ledger:
    def __init__(self, chart):
        self.chart = chart
        self.entries: dict[str, Entry] = {}
        self.artifacts: dict[str, str] = {}
        self._seq = 0

    def owner_of(self, key: str) -> str | None:
        """The role whose charter writes a prefix of `key` (the longest prefix wins), or None."""
        best = None
        for name, r in self.chart.roles.items():
            for p in r.writes:
                if key.startswith(p) and (best is None or len(p) > best[1]):
                    best = (name, len(p))
        return best[0] if best else None

    def read(self, key: str) -> Entry | None:
        return self.entries.get(key)

    def version(self, key: str) -> int:
        e = self.entries.get(key)
        return e.version if e else 0

    def write(self, key: str, value: Any, by: str, expected_version: int = 0, provenance: str = "trusted") -> int:
        """Write `value` as `by`, who read version `expected_version` (0 for a new key). Returns the new version.
        Raises NotOwner when `by` doesn't own the key, Conflict when the key's version isn't the one `by` read."""
        # TODO(Day 4 lab)
        self._seq += 1   # Day 4 lab: anyone writes anything, and the last writer silently wins
        self.entries[key] = Entry(key, value, by, self.version(key) + 1, provenance, self._seq)
        return self.entries[key].version

    def put_artifact(self, content: str, by: str) -> str:
        """Store `content` and return its reference, artifact:// and the first 12 hex digits of its SHA-256."""
        # TODO(Day 4 lab)
        return content   # Day 4 lab: the whole artifact travels in every message that mentions it

    def get(self, ref: str) -> str:
        return self.artifacts[ref]

    def context_for(self, role: str, budget_tokens: int = 400) -> str:
        """The ledger as `role` should see it: one line per entry whose key starts with a prefix the role reads,
        "key (vN, by owner): value", newest first, stopping before the lines would exceed budget_tokens
        (harness.model.estimate_tokens of the joined text). Artifact references stay references."""
        # TODO(Day 4 lab)
        return "\n".join(f"{e.key} (v{e.version}, by {e.by}): {e.value}" for e in self.entries.values())


@dataclass
class Progress:
    """The progress ledger's stall counter. A step that made no progress, or repeated an earlier step, is a stall;
    real progress resets the counter (this lab's simplification). Re-plan when stalls exceed STALL_LIMIT."""
    stalls: int = 0
    replans: int = 0
    history: list[str] = field(default_factory=list)

    def record(self, step_ok: bool, repeated: bool = False) -> None:
        # TODO(Day 4 lab)
        self.history.append("ok")   # Day 4 lab: nothing counts as a stall

    def needs_replan(self) -> bool:
        # TODO(Day 4 lab)
        return False

    def replanned(self) -> None:
        self.stalls, self.replans = 0, self.replans + 1
