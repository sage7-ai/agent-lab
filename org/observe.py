"""Day 9 (capstone, part 1): one trace per work order, across every agent, and tokens counted once.

- **One trace, many agents.** Every span of a work order shares its trace id; a worker's span names its parent, the
  lead's span. When the worker runs elsewhere (another process, another company's agent over A2A) the context travels
  as a W3C Trace Context `traceparent` header: version 00, a 32-hex-digit trace id, a 16-hex-digit parent span id
  and 2 hex digits of flags, `00-<trace-id>-<parent-id>-01`. Ids may not be all zeros.
- **OpenTelemetry's GenAI conventions** (status: Development) name an in-process agent span `invoke_agent {agent}`,
  application-defined control flow `invoke_workflow`, model calls `chat` and tool calls `execute_tool {tool}`. They
  warn that agent spans and inference spans can report the same tokens: count tokens from inference (chat) spans
  only.

`OrgTracer` has the same `span(name, attrs)` interface as harness.observe.Tracer, so a Harness writes into it.
"""
from __future__ import annotations

import hashlib
import re
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

HEX32, HEX16 = re.compile(r"^[0-9a-f]{32}$"), re.compile(r"^[0-9a-f]{16}$")


def traceparent(trace_id: str, span_id: str) -> str:
    """The traceparent header for a child of span_id in trace_id: "00-<trace_id>-<span_id>-01". ValueError when the
    trace id isn't 32 lowercase hex digits or the span id 16, or either is all zeros."""
    # >>> lab org=9
    if not HEX32.match(trace_id) or set(trace_id) == {"0"}:
        raise ValueError(f"bad trace id {trace_id!r}")
    if not HEX16.match(span_id) or set(span_id) == {"0"}:
        raise ValueError(f"bad span id {span_id!r}")
    return f"00-{trace_id}-{span_id}-01"
    # === stub
    # return f"00-{trace_id}-{span_id}-01"   # Day 9 lab: anything goes out, even ids a collector will drop
    # <<< lab


def parse_traceparent(header: str) -> tuple[str, str]:
    """(trace_id, parent span id) from a traceparent header. ValueError for anything that isn't version 00 with valid
    ids and two hex digits of flags."""
    # >>> lab org=9
    parts = header.strip().split("-")
    if len(parts) != 4 or parts[0] != "00" or not re.match(r"^[0-9a-f]{2}$", parts[3]):
        raise ValueError(f"bad traceparent {header!r}")
    traceparent(parts[1], parts[2])          # the same id rules
    return parts[1], parts[2]
    # === stub
    # _, trace_id, span_id, _ = header.split("-")   # Day 9 lab: no checks on what arrives
    # return trace_id, span_id
    # <<< lab


def tokens_by_role(spans: list["OrgSpan"]) -> dict[str, int]:
    """Tokens per agent for one trace: gen_ai.usage.input_tokens plus gen_ai.usage.output_tokens, from spans whose
    gen_ai.operation.name is "chat" only, grouped by their gen_ai.agent.name."""
    # >>> lab org=9
    out: dict[str, int] = {}
    for s in spans:
        if s.attrs.get("gen_ai.operation.name") != "chat":
            continue
        who = s.attrs.get("gen_ai.agent.name", "unknown")
        out[who] = out.get(who, 0) + int(s.attrs.get("gen_ai.usage.input_tokens", 0)) + \
            int(s.attrs.get("gen_ai.usage.output_tokens", 0))
    return out
    # === stub
    # out = {}   # Day 9 lab: every span's tokens, agent spans included, so a worker's tokens count twice
    # for s in spans:
    #     who = s.attrs.get("gen_ai.agent.name", "unknown")
    #     out[who] = out.get(who, 0) + int(s.attrs.get("gen_ai.usage.input_tokens", 0)) + int(s.attrs.get("gen_ai.usage.output_tokens", 0))
    # return out
    # <<< lab


@dataclass
class OrgSpan:
    name: str
    trace_id: str
    span_id: str
    parent_id: str | None
    attrs: dict[str, Any] = field(default_factory=dict)
    start: float = 0.0
    end: float | None = None
    status: str = "ok"


class OrgTracer:
    """Spans for one work order. `agent` is stamped on every span opened while it is set (gen_ai.agent.name), and a
    Harness's own "invoke_agent" span is renamed "invoke_agent <agent>". `remote_parent(header)` makes the next
    spans children of the span a traceparent header names, as a worker in another process would."""

    def __init__(self, order_id: str):
        self.trace_id = hashlib.sha256(order_id.encode()).hexdigest()[:32]
        self.spans: list[OrgSpan] = []
        self._stack: list[OrgSpan] = []
        self._remote: tuple[str, str] | None = None
        self.agent: str | None = None
        self._n = 0

    def _id(self) -> str:
        self._n += 1
        return hashlib.sha256(f"{self.trace_id}:{self._n}".encode()).hexdigest()[:16]

    @contextmanager
    def remote_parent(self, header: str):
        saved, self._remote = self._remote, parse_traceparent(header)
        stack, self._stack = self._stack, []
        try:
            yield
        finally:
            self._remote, self._stack = saved, stack

    @contextmanager
    def span(self, name: str, attrs: dict[str, Any] | None = None):
        attrs = dict(attrs or {})
        if self.agent:
            attrs.setdefault("gen_ai.agent.name", self.agent)
            if name == "invoke_agent":
                name = f"invoke_agent {self.agent}"
        if self._stack:
            trace, parent = self.trace_id, self._stack[-1].span_id
        elif self._remote:
            trace, parent = self._remote
        else:
            trace, parent = self.trace_id, None
        s = OrgSpan(name, trace, self._id(), parent, attrs, time.time())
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

    def current(self) -> OrgSpan | None:
        return self._stack[-1] if self._stack else None
