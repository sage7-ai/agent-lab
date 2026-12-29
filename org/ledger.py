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
        # >>> lab org=4
        owner = self.owner_of(key)
        if owner != by:
            raise NotOwner(f"{by} may not write {key} (owner: {owner or 'nobody'})")
        current = self.version(key)
        if current != expected_version:
            raise Conflict(f"{key} is at version {current}; {by} read version {expected_version}")
        self._seq += 1
        self.entries[key] = Entry(key, value, by, current + 1, provenance, self._seq)
        return current + 1
        # === stub
        # self._seq += 1   # Day 4 lab: anyone writes anything, and the last writer silently wins
        # self.entries[key] = Entry(key, value, by, self.version(key) + 1, provenance, self._seq)
        # return self.entries[key].version
        # <<< lab

    def put_artifact(self, content: str, by: str) -> str:
        """Store `content` and return its reference, artifact:// and the first 12 hex digits of its SHA-256."""
        # >>> lab org=4
        ref = ARTIFACT_PREFIX + hashlib.sha256(content.encode()).hexdigest()[:12]
        self.artifacts[ref] = content
        return ref
        # === stub
        # return content   # Day 4 lab: the whole artifact travels in every message that mentions it
        # <<< lab

    def get(self, ref: str) -> str:
        return self.artifacts[ref]

    def context_for(self, role: str, budget_tokens: int = 400) -> str:
        """The ledger as `role` should see it: one line per entry whose key starts with a prefix the role reads,
        "key (vN, by owner): value", newest first, stopping before the lines would exceed budget_tokens
        (harness.model.estimate_tokens of the joined text). Artifact references stay references."""
        # >>> lab org=4
        r = self.chart.role(role)
        reads = r.reads if r else []
        lines: list[str] = []
        for e in sorted(self.entries.values(), key=lambda e: -e.seq):
            if not any(e.key.startswith(p) for p in reads):
                continue
            line = f"{e.key} (v{e.version}, by {e.by}): {e.value}"
            if estimate_tokens("\n".join(lines + [line])) > budget_tokens:
                break
            lines.append(line)
        return "\n".join(lines)
        # === stub
        # return "\n".join(f"{e.key} (v{e.version}, by {e.by}): {e.value}" for e in self.entries.values())
        # <<< lab


@dataclass
class Progress:
    """The progress ledger's stall counter. A step that made no progress, or repeated an earlier step, is a stall;
    real progress resets the counter (this lab's simplification). Re-plan when stalls exceed STALL_LIMIT."""
    stalls: int = 0
    replans: int = 0
    history: list[str] = field(default_factory=list)

    def record(self, step_ok: bool, repeated: bool = False) -> None:
        # >>> lab org=4
        if step_ok and not repeated:
            self.stalls = 0
        else:
            self.stalls += 1
        self.history.append("ok" if step_ok and not repeated else "stall")
        # === stub
        # self.history.append("ok")   # Day 4 lab: nothing counts as a stall
        # <<< lab

    def needs_replan(self) -> bool:
        # >>> lab org=4
        return self.stalls > STALL_LIMIT
        # === stub
        # return False
        # <<< lab

    def replanned(self) -> None:
        self.stalls, self.replans = 0, self.replans + 1
