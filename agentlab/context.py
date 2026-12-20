"""Context rules for the harness. Day 3 lab.

The rule on current Claude models: the history you send is append-only. Changing `system`, `tools` or an earlier turn
throws away the prompt cache from that point, and makes every later thinking block fail the API's prefix check. On
Claude Opus 5.5 that is a possible 400 error; when no error comes back, Claude reasons from thinking about content that
has since changed. To shrink a long history, use server-side context editing (Settings.context_editing) or simple
compaction: summarise the whole run into one message and start a fresh conversation from it.
"""
from __future__ import annotations

import json
from typing import Callable


class HistoryEdited(AssertionError):
    pass


def _canon(x) -> str:
    return json.dumps(x, sort_keys=True, default=str)


def assert_append_only(prev: dict, nxt: dict) -> None:
    """Raise HistoryEdited unless `nxt` is `prev` plus new turns at the end.

    `prev` and `nxt` are two consecutive request bodies of the same run. system and tools must be identical, and every
    message in prev must appear unchanged, in the same position, in nxt.
    """
    # >>> lab day=3
    for key in ("system", "tools", "model"):
        if _canon(prev.get(key)) != _canon(nxt.get(key)):
            raise HistoryEdited(f"'{key}' changed between requests")
    pm, nm = prev.get("messages", []), nxt.get("messages", [])
    if len(nm) < len(pm):
        raise HistoryEdited(f"history shrank from {len(pm)} to {len(nm)} messages")
    for i, (a, b) in enumerate(zip(pm, nm)):
        if _canon(a) != _canon(b):
            raise HistoryEdited(f"messages[{i}] was edited")
    # === stub
    # raise NotImplementedError("Day 3 lab: compare system, tools and every earlier message")
    # <<< lab


COMPACT_PROMPT = (
    "Summarise this support-triage run for a fresh agent that will finish it. Keep: the ticket ID and the customer's "
    "request, every action already taken with its result, decisions made and why, and what is left to do. "
    "Drop: tool output that has already been used."
)


def compact(messages: list[dict], summarise: Callable[[list[dict], str], str]) -> list[dict]:
    """Simple compaction: replace the whole history with one user message holding a summary.

    Nothing from the old transcript is replayed, so no thinking block is tied to a prefix that no longer exists.
    Never call this in the middle of a tool round (an assistant tool_use still waiting for its tool_result).
    """
    last = messages[-1] if messages else None
    if last and last["role"] == "assistant" and any(
        isinstance(b, dict) and b.get("type") == "tool_use" for b in last.get("content", [])
    ):
        raise ValueError("cannot compact in the middle of a tool round")
    summary = summarise(messages, COMPACT_PROMPT)
    return [{"role": "user", "content": f"<summary_of_earlier_work>\n{summary}\n</summary_of_earlier_work>\nContinue the task."}]
