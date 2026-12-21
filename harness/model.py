"""The model side of the harness: what a model call returns, a scripted model for offline labs, and a live adapter.

Every lab in *Agent harnesses* runs offline against `ScriptedModel`, so the tests are free and deterministic. The
messages and responses have the same shape as the Anthropic Messages API (content blocks, `tool_use`, `tool_result`,
`stop_reason`, `usage`), so the harness you build drives a real model unchanged: see `ClaudeModel` at the bottom.

`ScriptedModel` also simulates prefix caching the way real providers do it: a request's leading messages that are
byte-identical to the previous request's are billed as cache reads. That makes Day 3 (context edits break the cache)
and Day 9 (cost) measurable offline.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable

Message = dict[str, Any]
Block = dict[str, Any]


def estimate_tokens(obj: Any) -> int:
    """A rough, deterministic token estimate: about four characters per token of the JSON form.

    Real tokenizers differ by model; use the provider's count-tokens endpoint when the number matters. For budgets and
    tests, a stable estimate is what we need.
    """
    text = obj if isinstance(obj, str) else json.dumps(obj, sort_keys=True, separators=(",", ":"))
    return max(1, (len(text) + 3) // 4)


def text_of(content: Any) -> str:
    """The plain text of a message's content (a string, or a list of blocks)."""
    if isinstance(content, str):
        return content
    out = []
    for b in content or []:
        if b.get("type") == "text":
            out.append(b.get("text", ""))
        elif b.get("type") == "tool_result":
            out.append(text_of(b.get("content", "")))
    return "\n".join(out)


def text(t: str) -> Block:
    return {"type": "text", "text": t}


def tool_use(name: str, input: dict[str, Any], id: str | None = None) -> Block:
    return {"type": "tool_use", "id": id or f"toolu_{name}", "name": name, "input": input}


def reply(*blocks: Block | str, stop_reason: str | None = None) -> dict[str, Any]:
    """A scripted response. stop_reason defaults to tool_use when a block calls a tool, else end_turn."""
    content = [text(b) if isinstance(b, str) else b for b in blocks]
    if stop_reason is None:
        stop_reason = "tool_use" if any(b["type"] == "tool_use" for b in content) else "end_turn"
    return {"content": content, "stop_reason": stop_reason}


@dataclass
class ScriptedModel:
    """Plays back a script of responses. Each entry is a response dict, or a function of (messages, tools) that
    returns one, so a script can react to what the harness actually sent (a tool result, a cleared context).

    `requests` keeps every request the harness made, for tests and for the cost and caching labs.
    """

    script: list[dict[str, Any] | Callable[[list[Message], list[dict]], dict[str, Any]]]
    name: str = "scripted-model"
    output_tokens: int = 50
    caching: bool = True
    requests: list[dict[str, Any]] = field(default_factory=list)

    def __call__(self, *, system: str, messages: list[Message], tools: list[dict], model: str | None = None) -> dict[str, Any]:
        if len(self.requests) >= len(self.script):
            raise RuntimeError(f"the script has only {len(self.script)} responses; the harness asked for another one")
        step = self.script[len(self.requests)]
        resp = step(messages, tools) if callable(step) else step
        usage = self._usage(system, messages, tools)
        self.requests.append({"system": system, "messages": json.loads(json.dumps(messages)), "tools": tools,
                              "model": model or self.name})
        ids = iter(range(10_000))
        content = []
        for b in resp["content"]:   # give every tool call a unique id, as a real API does
            b = dict(b)
            if b["type"] == "tool_use":
                b["id"] = f"toolu_{len(self.requests):03d}_{next(ids)}"
            content.append(b)
        return {"content": content, "stop_reason": resp["stop_reason"], "usage": usage, "model": model or self.name}

    def _usage(self, system: str, messages: list[Message], tools: list[dict]) -> dict[str, int]:
        """Usage as a provider with automatic prefix caching would bill it: the leading part of the request that is
        identical to the previous request is a cache read; everything after it is written to the cache. With
        caching=False, every input token is billed at the base input price."""
        cur = [json.dumps(x, sort_keys=True) for x in [tools, system] + list(messages)]
        total = sum(estimate_tokens(x) for x in cur)
        if not self.caching:
            return {"input_tokens": total, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0,
                    "output_tokens": self.output_tokens}
        prev: list[str] = []
        if self.requests:
            last = self.requests[-1]
            prev = [json.dumps(x, sort_keys=True) for x in [last["tools"], last["system"]] + last["messages"]]
        same = 0
        for a, b in zip(cur, prev):
            if a != b:
                break
            same += 1
        cached = sum(estimate_tokens(x) for x in cur[:same]) if same >= 2 else 0   # tools and system must match first
        return {"input_tokens": 0, "cache_read_input_tokens": cached, "cache_creation_input_tokens": total - cached,
                "output_tokens": self.output_tokens}


class ClaudeModel:
    """The same interface against the real Messages API (optional; the labs never need it).

        model = ClaudeModel()                      # credentials from `ant auth login` or ANTHROPIC_API_KEY
        Harness(model, tools, system="...").run("...")

    Kept deliberately small: adaptive thinking, explicit effort, prompt caching on the static prefix plus automatic
    caching for the tail. Thinking blocks come back in `content` and must be sent back unchanged, which the harness
    does because it appends the assistant turn exactly as received.
    """

    def __init__(self, model: str = "claude-opus-5-5", max_tokens: int = 8000, effort: str = "medium"):
        import anthropic

        self.client = anthropic.Anthropic(max_retries=2, timeout=120.0)
        self.model, self.max_tokens, self.effort = model, max_tokens, effort
        self.requests: list[dict[str, Any]] = []

    def __call__(self, *, system: str, messages: list[Message], tools: list[dict], model: str | None = None) -> dict[str, Any]:
        params = {
            "model": model or self.model, "max_tokens": self.max_tokens, "messages": messages, "tools": tools,
            "system": [{"type": "text", "text": system or "You are a careful agent.", "cache_control": {"type": "ephemeral"}}],
            "thinking": {"type": "adaptive"}, "output_config": {"effort": self.effort},
            "cache_control": {"type": "ephemeral"},
        }
        r = self.client.messages.create(**params)
        self.requests.append({"model": params["model"]})
        u = r.usage
        return {
            "content": [b.model_dump(exclude_none=True) for b in r.content],
            "stop_reason": r.stop_reason,
            "usage": {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
                      "cache_read_input_tokens": getattr(u, "cache_read_input_tokens", 0) or 0,
                      "cache_creation_input_tokens": getattr(u, "cache_creation_input_tokens", 0) or 0},
            "model": params["model"],   # the id we asked for, which is what the price table is keyed on
        }
