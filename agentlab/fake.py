"""A scripted stand-in for the Anthropic client, so harness tests run offline, free and deterministically.

Tests of the harness (loop, policy, retries) belong here. Tests of the model's judgment belong in evals/.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any, Callable

_ids = itertools.count(1)


@dataclass
class Block:
    type: str
    text: str = ""
    id: str = ""
    name: str = ""
    input: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        if self.type == "text":
            return {"type": "text", "text": self.text}
        if self.type == "tool_use":
            return {"type": "tool_use", "id": self.id, "name": self.name, "input": self.input}
        return {"type": self.type}


@dataclass
class Usage:
    input_tokens: int = 1000
    output_tokens: int = 200
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0
    iterations: list = field(default_factory=list)   # per-attempt usage, present when a fallback ran


@dataclass
class Response:
    content: list[Block]
    stop_reason: str
    usage: Usage = field(default_factory=Usage)
    model: str = "claude-opus-5-5"
    stop_details: Any = None


def text(t: str, **kw) -> Response:
    return Response([Block("text", text=t)], "end_turn", **kw)


def tool(name: str, **input) -> Response:
    """One tool call."""
    return tools((name, input))


def tools(*calls: tuple[str, dict], **kw) -> Response:
    """Several tool calls in one turn (parallel tool use)."""
    blocks = [Block("tool_use", id=f"toolu_{next(_ids):04d}", name=n, input=i) for n, i in calls]
    return Response(blocks, "tool_use", **kw)


class _Messages:
    def __init__(self, owner: "FakeClient"):
        self.owner = owner

    def create(self, **params):
        self.owner.calls.append(params)
        if callable(self.owner.script):
            return self.owner.script(params)
        if not self.owner.script:
            raise AssertionError("FakeClient ran out of scripted responses")
        nxt = self.owner.script.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


class FakeClient:
    """`script` is a list of Responses (or exceptions) returned in order, or a function of the request params."""

    def __init__(self, script: list | Callable[[dict], Response]):
        self.script = script
        self.calls: list[dict] = []
        self.messages = _Messages(self)
        self.beta = type("Beta", (), {"messages": self.messages})()
