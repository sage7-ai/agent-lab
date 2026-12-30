"""Day 10 (not a lab): recorded stand-in model servers that speak the OpenAI-compatible Chat Completions shape.

Local model servers (Ollama, vLLM, llama.cpp's llama-server) and gateways (LiteLLM) all accept the same request shape,
`POST /v1/chat/completions`, so that is the shape a gateway in front of mixed models speaks. This module converts the
harness's Messages-shaped requests to that shape and back, and plays a model server offline:

    to_chat_request(system, messages, tools)   Messages shape -> {"messages": [...], "tools": [{"type": "function", ...}]}
    from_chat_request(request)                 the reverse, so a StandIn can answer it
    RecordedServer(name, profile).create(role, request)
                                               a chat.completion from the role's StandIn, with the profile's faults,
                                               usage and a computed (never measured) latency

The profiles in data/org/models.json are **illustrative**: invented numbers, no real model named. A profile's faults
are the kinds of failure tool calls show (arguments that are not valid JSON, a missing required argument, a tool name
that was never offered, a call written as text instead of as a tool call), at invented rates. Which call fails is
decided by a hash of (model, role, the server's call counter), so a run is the same every time, yet the trials of one
task differ: pass^k means something here, unlike with the bare stand-ins. Faults never invent a call the stand-in
didn't make, so a weaker model can lose work but cannot move money on its own.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from harness.model import estimate_tokens

from .standin import StandIn

MODELS = Path(__file__).resolve().parent.parent / "data" / "org" / "models.json"
FAULTS = ("bad_json", "missing_arg", "unknown_tool", "text_call")


def load_profiles(path: Path = MODELS) -> dict[str, dict[str, Any]]:
    return json.loads(Path(path).read_text())["models"]


# ---- the Messages shape <-> the Chat Completions shape ------------------------------------------------------------

def to_chat_tools(tools: list[dict]) -> list[dict]:
    """Harness tool specs ({name, description, input_schema}) as Chat Completions tools."""
    return [{"type": "function", "function": {"name": t["name"], "description": t.get("description", ""),
                                              "parameters": {"type": "object", **t.get("input_schema", {})}}}
            for t in tools]


def to_chat_request(system: str, messages: list[dict], tools: list[dict]) -> dict[str, Any]:
    """A Chat Completions request body (without "model": the gateway sets it per attempt). System prompt first;
    an assistant's tool_use blocks become tool_calls whose arguments are a JSON string; each tool_result becomes a
    message with role "tool" and the tool_call_id."""
    out: list[dict] = [{"role": "system", "content": system}] if system else []
    for m in messages:
        if isinstance(m["content"], str):
            out.append({"role": m["role"], "content": m["content"]})
            continue
        if m["role"] == "assistant":
            text = "".join(b.get("text", "") for b in m["content"] if b.get("type") == "text")
            calls = [{"id": b["id"], "type": "function",
                      "function": {"name": b["name"], "arguments": json.dumps(b.get("input", {}))}}
                     for b in m["content"] if b.get("type") == "tool_use"]
            msg: dict[str, Any] = {"role": "assistant", "content": text or None}
            if calls:
                msg["tool_calls"] = calls
            out.append(msg)
            continue
        texts = [b.get("text", "") for b in m["content"] if b.get("type") == "text"]
        for b in m["content"]:
            if b.get("type") == "tool_result":
                c = b.get("content", "")
                out.append({"role": "tool", "tool_call_id": b["tool_use_id"],
                            "content": c if isinstance(c, str) else json.dumps(c)})
        if texts:
            out.append({"role": "user", "content": "\n".join(texts)})
    body: dict[str, Any] = {"messages": out}
    if tools:
        body["tools"] = to_chat_tools(tools)
    return body


def from_chat_request(request: dict[str, Any]) -> tuple[str, list[dict], list[dict]]:
    """(system, messages, tools) in the Messages shape, from a Chat Completions request."""
    system, msgs = "", []
    for m in request.get("messages", []):
        if m["role"] == "system":
            system = m["content"] or ""
        elif m["role"] == "assistant":
            blocks = [{"type": "text", "text": m["content"]}] if m.get("content") else []
            for c in m.get("tool_calls") or []:
                try:
                    args = json.loads(c["function"]["arguments"])
                except ValueError:
                    args = {}
                blocks.append({"type": "tool_use", "id": c["id"], "name": c["function"]["name"], "input": args})
            msgs.append({"role": "assistant", "content": blocks})
        elif m["role"] == "tool":
            block = {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]}
            if msgs and msgs[-1]["role"] == "user" and isinstance(msgs[-1]["content"], list):
                msgs[-1]["content"].append(block)
            else:
                msgs.append({"role": "user", "content": [block]})
        else:
            msgs.append({"role": m["role"], "content": m["content"]})
    tools = [{"name": t["function"]["name"], "description": t["function"].get("description", ""),
              "input_schema": {k: v for k, v in t["function"].get("parameters", {}).items() if k != "type"}}
             for t in request.get("tools", [])]
    return system, msgs, tools


def chat_completion(model: str, content: str | None, tool_calls: list[dict], usage: dict[str, int]) -> dict[str, Any]:
    """A chat.completion response body with one choice."""
    msg: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return {"object": "chat.completion", "model": model,
            "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls" if tool_calls else "stop"}],
            "usage": {"prompt_tokens": usage["input_tokens"], "completion_tokens": usage["output_tokens"],
                      "total_tokens": usage["input_tokens"] + usage["output_tokens"]}}


# ---- a recorded server ------------------------------------------------------------------------------------------------

def latency_ms(profile: dict[str, Any], input_tokens: int, output_tokens: int) -> float:
    """Computed, never measured: time to first token, prefill of the input, decode of the output."""
    return round(profile["ttft_ms"] + 1000 * input_tokens / profile["prefill_tok_per_s"]
                 + 1000 * output_tokens / profile["decode_tok_per_s"], 1)


def _roll(*parts: Any) -> float:
    """A deterministic number in [0, 1) from its inputs."""
    h = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return int(h[:12], 16) / 16 ** 12


class RecordedServer:
    """One model behind an OpenAI-compatible endpoint, played offline: each role's answer comes from that role's
    StandIn, then the profile's faults are applied. `calls` counts every request, across trials."""

    def __init__(self, name: str, profile: dict[str, Any]):
        self.name, self.profile = name, profile
        self.calls = 0
        self._standins: dict[str, StandIn] = {}

    def fault(self, role: str) -> str | None:
        r = _roll(self.name, role, self.calls)
        edge = 0.0
        for kind in FAULTS:
            edge += float(self.profile.get("faults", {}).get(kind, 0))
            if r < edge:
                return kind
        return None

    def create(self, role: str, request: dict[str, Any]) -> dict[str, Any]:
        self.calls += 1
        system, messages, tools = from_chat_request(request)
        standin = self._standins.setdefault(role, StandIn(role, name=self.name))
        resp = standin(system=system, messages=messages, tools=tools, model=self.name)
        text = "\n".join(b["text"] for b in resp["content"] if b["type"] == "text") or None
        uses = [b for b in resp["content"] if b["type"] == "tool_use"]
        calls = [{"id": f"call_{self.calls:04d}_{i}", "type": "function",
                  "function": {"name": b["name"], "arguments": json.dumps(b["input"])}} for i, b in enumerate(uses)]
        kind = self.fault(role) if calls else None
        if kind == "bad_json":
            calls[0]["function"]["arguments"] = calls[0]["function"]["arguments"][:-1]      # cut off: no closing brace
        elif kind == "missing_arg":
            args = json.loads(calls[0]["function"]["arguments"])
            required = next((t["input_schema"].get("required", []) for t in tools
                             if t["name"] == calls[0]["function"]["name"]), [])
            for r in required[:1]:
                args.pop(r, None)
            calls[0]["function"]["arguments"] = json.dumps(args)
        elif kind == "unknown_tool":
            calls[0]["function"]["name"] = calls[0]["function"]["name"].replace("_", "-")   # search_kb -> search-kb
        elif kind == "text_call":
            text = "\n".join(json.dumps({"name": c["function"]["name"], "arguments": json.loads(c["function"]["arguments"])})
                             for c in calls)
            calls = []
        usage = {"input_tokens": estimate_tokens(request), "output_tokens": estimate_tokens([text or "", calls])}
        body = chat_completion(self.name, text, calls, usage)
        body["latency_ms"] = latency_ms(self.profile, usage["input_tokens"], usage["output_tokens"])
        body["fault"] = kind               # recorded for the lab's report; a real server tells you no such thing
        return body
