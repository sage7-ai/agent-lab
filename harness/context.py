"""Layer 3: context engineering (Day 3).

The context window is a budget, not a bucket. Models recall less as context grows ("context rot"), every token is
paid for on every call, and a long tool output from turn 3 is still being re-read at turn 40. This layer decides what
the model sees on each call. It never edits the session's record (Day 4); it builds a view for one call.

Two edits, cheapest first:
1. Clear old tool results. Keep the most recent N in full; replace older ones with a one-line placeholder that says
   which tool produced them, so the model can call it again if it needs the content. Tool calls stay paired with
   their results, which the API requires.
2. Compact. If the view is still over budget, replace the middle of the conversation with one summary message and
   keep the task (the first message) and the most recent turns verbatim.

Both edits change the request's prefix, which costs a cache miss on the next call (Day 9). So edit in steps, not on
every call: a trigger well below the hard limit, then clear enough to last a while.
"""
from __future__ import annotations

import json
from typing import Callable

from .model import Message, estimate_tokens, text_of

CLEARED = "[cleared to save context: this was the output of {tool}. Call it again if you need it.]"


def tokens(messages: list[Message]) -> int:
    return sum(estimate_tokens(m) for m in messages)


def default_summary(messages: list[Message]) -> str:
    """A deterministic summary for offline labs: which tools ran and what the assistant said. In production you would
    ask a model for a high-fidelity summary (decisions, open questions, files touched) instead."""
    lines = []
    for m in messages:
        if m["role"] == "assistant":
            for b in m["content"] if isinstance(m["content"], list) else []:
                if b.get("type") == "tool_use":
                    lines.append(f"- called {b['name']}({json.dumps(b.get('input', {}), sort_keys=True)[:120]})")
                elif b.get("type") == "text" and b.get("text", "").strip():
                    lines.append(f"- said: {b['text'].strip()[:160]}")
    return "Summary of earlier work in this session:\n" + "\n".join(lines[-40:])


class Context:
    def __init__(self, budget_tokens: int = 50_000, keep_tool_results: int = 3, keep_recent_messages: int = 6,
                 summarize: Callable[[list[Message]], str] = default_summary):
        self.budget, self.keep_results, self.keep_recent = budget_tokens, keep_tool_results, keep_recent_messages
        self.summarize = summarize
        self.cleared = 0      # how many tool results were cleared on the last fit
        self.compacted = False

    def fit(self, messages: list[Message]) -> list[Message]:
        """The view of `messages` to send on this call. Never mutates `messages`."""
        # >>> lab harness=3
        self.cleared, self.compacted = 0, False
        if tokens(messages) <= self.budget:
            return messages
        view = json.loads(json.dumps(messages))   # a deep copy: the session's record stays intact
        names = {b["id"]: b["name"] for m in view if m["role"] == "assistant" and isinstance(m["content"], list)
                 for b in m["content"] if b.get("type") == "tool_use"}
        results = [b for m in view if m["role"] == "user" and isinstance(m["content"], list)
                   for b in m["content"] if b.get("type") == "tool_result"]
        for b in results[: max(0, len(results) - self.keep_results)]:
            b["content"] = CLEARED.format(tool=names.get(b["tool_use_id"], "a tool"))
            self.cleared += 1
        if tokens(view) <= self.budget:
            return view
        # Still too big: compact the middle. Cut only where a user message starts with plain text or the task, so a
        # tool_use is never separated from its tool_result.
        cut = max(1, len(view) - self.keep_recent)
        while cut < len(view) and not _safe_start(view[cut]):
            cut += 1
        if cut >= len(view) - 1 or cut <= 1:
            return view
        summary = {"role": "user", "content": self.summarize(view[1:cut])}
        ack = {"role": "assistant", "content": [{"type": "text", "text": "Understood. Continuing from the summary."}]}
        self.compacted = True
        return [view[0], ack, summary, *_after_summary(view[cut:])]
        # === stub
        # return messages   # Day 3 lab: everything, every call, until the context window overflows
        # <<< lab


def _safe_start(m: Message) -> bool:
    """A message the conversation can resume at: an assistant turn (its tool results follow it)."""
    return m["role"] == "assistant"


def _after_summary(rest: list[Message]) -> list[Message]:
    """Roles must alternate. After [task, ack, summary(user)], the kept tail must start with an assistant turn."""
    return rest if rest and rest[0]["role"] == "assistant" else [{"role": "assistant", "content": [
        {"type": "text", "text": "Continuing."}]}, *rest]


def prefix_kept(before: list[Message], after: list[Message]) -> int:
    """How many leading messages two requests share byte-for-byte: the part a prefix cache can reuse."""
    n = 0
    for a, b in zip(before, after):
        if json.dumps(a, sort_keys=True) != json.dumps(b, sort_keys=True):
            break
        n += 1
    return n


def describe(messages: list[Message]) -> list[str]:
    """One line per message, for looking at a context by eye: role, size, and the start of the text."""
    return [f"{i:3d} {m['role']:9s} {estimate_tokens(m):6d} tok  {text_of(m['content'])[:60]!r}"
            for i, m in enumerate(messages)]


__all__ = ["Context", "tokens", "default_summary", "prefix_kept", "describe", "CLEARED"]
