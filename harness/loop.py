"""Layer 1: the agent loop (Day 1).

The loop is the smallest part of a harness and the part every other layer plugs into:

    call the model -> append its turn unchanged -> decide on the stop reason -> run the tools it asked for
    -> send every result back in one message -> repeat until it is done or a limit says stop

`Harness` owns the loop and the limits. The other layers are optional parts it calls at fixed points, so you can add
them one day at a time without touching the loop again:

    context   (Day 3)  shapes what the model sees on each call          prepare()
    session   (Day 4)  records every event durably, for resume          emit()
    permissions (Day 6) decides whether a tool call may run              execute()
    tracer    (Day 7)  spans for every model call and tool call          call_model(), execute()
    meter     (Day 9)  prices every call; the cost budget reads it       call_model(), over_budget()
"""
from __future__ import annotations

import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any

from .model import Message, text_of

STATUSES = ("done", "refused", "truncated", "max_turns", "budget_exceeded")


@dataclass
class Result:
    status: str                      # one of STATUSES
    messages: list[Message]
    turns: int
    final_text: str = ""
    usage: dict[str, int] = field(default_factory=dict)
    cost_usd: float = 0.0


class Harness:
    def __init__(self, model, tools=None, *, system: str = "", max_turns: int = 20, max_cost_usd: float | None = None,
                 context=None, session=None, permissions=None, tracer=None, meter=None, model_name: str | None = None):
        from .tools import Registry

        self.model, self.tools, self.system = model, tools or Registry(), system
        self.max_turns, self.max_cost_usd = max_turns, max_cost_usd
        self.context, self.session, self.permissions = context, session, permissions
        self.tracer, self.meter, self.model_name = tracer, meter, model_name
        self.usage: dict[str, int] = {}

    # ---- the parts the loop calls. Later layers plug in here; the loop never changes. ----

    def prepare(self, messages: list[Message]) -> list[Message]:
        """What the model sees this call. Without a context layer, everything so far."""
        return self.context.fit(messages) if self.context else messages

    def call_model(self, messages: list[Message]) -> dict[str, Any]:
        span = self.tracer.span("chat", {"gen_ai.operation.name": "chat"}) if self.tracer else nullcontext()
        with span as s:
            t0 = time.perf_counter()
            resp = self.model(system=self.system, messages=self.prepare(messages), tools=self.tools.specs(),
                              model=self.model_name)
            for k, v in (resp.get("usage") or {}).items():
                self.usage[k] = self.usage.get(k, 0) + int(v or 0)
            if self.meter:
                self.meter.add(resp.get("model") or self.model_name or "", resp.get("usage") or {})
            if s is not None:
                s.attrs.update({"gen_ai.response.finish_reasons": [resp["stop_reason"]],
                                "gen_ai.usage.input_tokens": (resp.get("usage") or {}).get("input_tokens", 0),
                                "gen_ai.usage.output_tokens": (resp.get("usage") or {}).get("output_tokens", 0),
                                "duration_ms": round((time.perf_counter() - t0) * 1000, 3)})
            return resp

    def execute(self, call: dict[str, Any]) -> dict[str, Any]:
        """Run one tool call and return its tool_result block. Permissions (Day 6) decide first."""
        span = (self.tracer.span(f"execute_tool {call['name']}", {"gen_ai.operation.name": "execute_tool",
                                                                   "gen_ai.tool.name": call["name"],
                                                                   "gen_ai.tool.call.id": call["id"]})
                if self.tracer else nullcontext())
        with span as s:
            if self.permissions:
                verdict = self.permissions.check(call["name"], call.get("input") or {})
                if not verdict.allowed:
                    self.emit("denied", {"tool": call["name"], "input": call.get("input"), "reason": verdict.reason})
                    if s is not None:
                        s.attrs["error.type"] = "permission_denied"
                    return {"type": "tool_result", "tool_use_id": call["id"], "is_error": True,
                            "content": f"Not run: {verdict.reason}. Choose another approach or ask the user."}
            result = self.tools.call(call["name"], call.get("input") or {}, call["id"])
            if self.permissions:
                self.permissions.observe(call["name"], result)
            if s is not None and result.get("is_error"):
                s.attrs["error.type"] = "tool_error"
            return result

    def emit(self, kind: str, data: dict[str, Any]) -> None:
        if self.session:
            self.session.append(kind, data)

    def over_budget(self) -> bool:
        return bool(self.meter and self.max_cost_usd is not None and self.meter.total_usd > self.max_cost_usd)

    def finish(self, status: str, messages: list[Message], turns: int) -> Result:
        final = ""
        if messages and messages[-1]["role"] == "assistant":
            final = text_of(messages[-1]["content"])
        self.emit("finish", {"status": status, "turns": turns})
        return Result(status, messages, turns, final, dict(self.usage), self.meter.total_usd if self.meter else 0.0)

    # ---- the loop ----

    def run(self, task: str, messages: list[Message] | None = None, first_turn: int = 1) -> Result:
        """Run until the model is done or a limit stops it. `messages` and `first_turn` let Day 4's resume continue
        a session instead of starting over."""
        if messages is None:
            messages = [{"role": "user", "content": task}]
            self.emit("user", {"content": task})
        root = self.tracer.span("invoke_agent", {"gen_ai.operation.name": "invoke_agent"}) if self.tracer else nullcontext()
        with root:
            return self._loop(messages, first_turn)

    def _loop(self, messages: list[Message], first_turn: int) -> Result:
        # >>> lab harness=1
        for turn in range(first_turn, self.max_turns + 1):
            resp = self.call_model(messages)
            # The assistant turn goes back exactly as received: thinking blocks and tool calls included.
            messages.append({"role": "assistant", "content": resp["content"]})
            self.emit("assistant", {"content": resp["content"], "turn": turn})
            stop = resp["stop_reason"]
            if stop == "refusal":
                return self.finish("refused", messages, turn)
            if stop == "max_tokens":
                # A truncated turn may hold a half-written tool call. Never run it.
                return self.finish("truncated", messages, turn)
            if stop == "pause_turn":
                continue   # a server-side tool paused a long turn: send the conversation back as it is
            calls = [b for b in resp["content"] if b.get("type") == "tool_use"]
            if not calls:
                return self.finish("done", messages, turn)
            results = [self.execute(c) for c in calls]
            messages.append({"role": "user", "content": results})   # every result, in one message
            self.emit("tool_results", {"content": results, "turn": turn})
            if self.over_budget():
                return self.finish("budget_exceeded", messages, turn)
        return self.finish("max_turns", messages, self.max_turns)
        # === stub
        # raise NotImplementedError("Day 1 lab: write the loop. See the course page, or run: lab")
        # <<< lab
