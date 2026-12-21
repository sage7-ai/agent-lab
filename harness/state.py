"""Layer 4: memory and state (Day 4).

Two different things, often confused:

- **Session state**: the append-only log of what happened in this run. It is the source of truth the harness can
  always rebuild the conversation from, so a crashed or redeployed harness resumes where it stopped instead of
  starting over (Anthropic's Managed Agents keep exactly this outside the harness: wake(session) -> getSession ->
  resume from the last event). The context window is a view of it (Day 3); the log itself is never edited.
- **Memory**: what an agent chooses to keep across sessions, as files it reads and writes through tools (the shape of
  Anthropic's memory tool: view, create, str_replace, delete under /memories). Memory is untrusted input to the next
  session: it can be wrong, stale or planted, so it is scoped to one directory and never executed.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .model import Message

KINDS = ("user", "assistant", "tool_results", "denied", "finish", "note")


class Session:
    """An append-only JSONL event log. One file per session; every line is {"seq", "kind", "data"}."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch(exist_ok=True)

    def append(self, kind: str, data: dict[str, Any]) -> int:
        if kind not in KINDS:
            raise ValueError(f"unknown event kind {kind!r}")
        seq = len(self.events())
        with self.path.open("a") as fh:
            fh.write(json.dumps({"seq": seq, "kind": kind, "data": data}) + "\n")
            fh.flush()
            os.fsync(fh.fileno())   # written before we act on it: a crash after this line loses nothing
        return seq

    def events(self, start: int = 0, end: int | None = None) -> list[dict[str, Any]]:
        """Positional slices of the log, like Managed Agents' getEvents()."""
        lines = [json.loads(x) for x in self.path.read_text().splitlines() if x.strip()]
        return lines[start:end]

    def messages(self) -> list[Message]:
        """Rebuild the conversation from the log: user -> user message, assistant -> assistant message,
        tool_results -> a user message of results. Other events (denials, notes, finish) are not messages."""
        # >>> lab harness=4
        out: list[Message] = []
        for e in self.events():
            if e["kind"] == "user":
                out.append({"role": "user", "content": e["data"]["content"]})
            elif e["kind"] == "assistant":
                out.append({"role": "assistant", "content": e["data"]["content"]})
            elif e["kind"] == "tool_results":
                out.append({"role": "user", "content": e["data"]["content"]})
        return out
        # === stub
        # raise NotImplementedError("Day 4 lab: rebuild the conversation from the event log")
        # <<< lab

    def status(self) -> str | None:
        """The finish status if the run ended, else None (it crashed or is still running)."""
        done = [e for e in self.events() if e["kind"] == "finish"]
        return done[-1]["data"]["status"] if done else None


def resume(harness, session: Session):
    """Continue an interrupted run from its session log. A finished run is not run again."""
    if session.status() is not None:
        raise ValueError(f"this session already finished ({session.status()}); start a new one")
    messages = session.messages()
    if not messages:
        raise ValueError("the session is empty: nothing to resume")
    turns = sum(1 for e in session.events() if e["kind"] == "assistant")
    harness.session = session
    if messages[-1]["role"] == "assistant":
        # Crashed after the model answered but before its tools ran. The tool calls are in the log: run them now.
        calls = [b for b in messages[-1]["content"] if b.get("type") == "tool_use"]
        if calls:
            results = [harness.execute(c) for c in calls]
            messages.append({"role": "user", "content": results})
            harness.emit("tool_results", {"content": results, "turn": turns})
        else:
            return harness.finish("done", messages, turns)
    return harness.run("", messages=messages, first_turn=turns + 1)


class Memory:
    """File-based memory under one root directory, in the shape of Anthropic's memory tool."""

    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, rel: str) -> Path:
        """The real path for a memory path like '/memories/notes.md' or 'notes.md'. Refuses anything that would land
        outside the root: '..', absolute paths elsewhere, and symlinks that point out."""
        # >>> lab harness=4
        rel = rel.strip()
        if rel.startswith("/memories"):
            rel = rel[len("/memories"):]
        rel = rel.lstrip("/")
        if not rel or "\x00" in rel:
            raise ValueError("give a file path under /memories, e.g. /memories/notes.md")
        p = (self.root / rel).resolve()
        if p != self.root and self.root not in p.parents:
            raise ValueError(f"{rel!r} is outside the memory directory")
        return p
        # === stub
        # return self.root / rel   # Day 4 lab: '../../etc/passwd' walks right out of the memory directory
        # <<< lab

    def view(self, path: str = "/memories") -> str:
        p = self.root if path.strip().rstrip("/") in ("", "/memories") else self.path(path)
        if p.is_dir():
            items = sorted(str(x.relative_to(self.root)) for x in p.rglob("*") if x.is_file())
            return "\n".join(items) if items else "(no memories yet)"
        if not p.exists():
            raise FileNotFoundError(f"no memory at {path}")
        return "\n".join(f"{i:4d}  {line}" for i, line in enumerate(p.read_text().splitlines(), 1))

    def create(self, path: str, file_text: str) -> str:
        p = self.path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(file_text)
        return f"saved {path}"

    def str_replace(self, path: str, old_str: str, new_str: str) -> str:
        p = self.path(path)
        text = p.read_text()
        n = text.count(old_str)
        if n != 1:   # zero or several matches: refuse, rather than guess which one was meant
            raise ValueError(f"old_str must appear exactly once in {path}; it appears {n} times")
        p.write_text(text.replace(old_str, new_str, 1))
        return f"updated {path}"

    def delete(self, path: str) -> str:
        self.path(path).unlink()
        return f"deleted {path}"

    def register(self, registry) -> None:
        """Expose memory as one tool, `memory`, with a command argument, like Anthropic's memory tool."""
        def memory(command: str, path: str = "/memories", file_text: str = "", old_str: str = "", new_str: str = ""):
            if command == "view":
                return self.view(path)
            if command == "create":
                return self.create(path, file_text)
            if command == "str_replace":
                return self.str_replace(path, old_str, new_str)
            if command == "delete":
                return self.delete(path)
            raise ValueError(f"unknown command {command!r}")

        registry.add("memory", "Your memory directory, kept across sessions. View it at the start of a task; save "
                     "what a future session would need (decisions, conventions, what failed and why), not a diary.",
                     {"properties": {"command": {"type": "string", "enum": ["view", "create", "str_replace", "delete"]},
                                     "path": {"type": "string"}, "file_text": {"type": "string"},
                                     "old_str": {"type": "string"}, "new_str": {"type": "string"}},
                      "required": ["command"]}, memory)
