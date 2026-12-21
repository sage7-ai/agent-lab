"""Layer 2: tools and the agent-computer interface (Day 2).

A tool is a contract between a deterministic system and a non-deterministic caller. The model only ever sees three
things about it: the name, the description and the input schema. And it only learns what happened from the result
text. So the interface is the product (SWE-agent's "ACI" result: interface design alone moved scores).

What this registry enforces, because the model will eventually get each of these wrong:
- unknown tool names and invalid arguments come back as a readable error the model can fix, never a crash;
- a tool that raises returns its error as an `is_error` result, so the loop continues and the model can recover;
- huge outputs are truncated with a hint saying how to get the rest, instead of flooding the context window.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

MAX_RESULT_CHARS = 8_000
TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "object": dict, "array": list}


@dataclass
class Tool:
    name: str
    description: str
    schema: dict[str, Any]
    fn: Callable[..., Any]
    untrusted_output: bool = False   # returns text from outside (web, email, tickets): Day 6 taint tracking
    external: bool = False           # can send data out or change the outside world: Day 6


def validate(schema: dict[str, Any], args: dict[str, Any]) -> list[str]:
    """Problems with `args` against a JSON-Schema subset (required, type, enum, additionalProperties), as short
    sentences the model can act on. An empty list means valid."""
    # TODO(Day 2 lab)
    return []   # Day 2 lab: no validation yet, so bad arguments reach the tool


class Registry:
    def __init__(self) -> None:
        self.tools: dict[str, Tool] = {}

    def add(self, name: str, description: str, schema: dict[str, Any], fn: Callable[..., Any], **flags: bool) -> Tool:
        if name in self.tools:
            raise ValueError(f"tool {name!r} is already registered")
        schema = {"type": "object", "additionalProperties": False, **schema}
        self.tools[name] = Tool(name, description, schema, fn, **flags)
        return self.tools[name]

    def tool(self, name: str, description: str, schema: dict[str, Any], **flags: bool):
        """Decorator form: @registry.tool("read_file", "Read a file ...", {...})"""
        def wrap(fn):
            self.add(name, description, schema, fn, **flags)
            return fn
        return wrap

    def specs(self) -> list[dict[str, Any]]:
        """Tool definitions in API form. Sorted by name, so the request prefix is byte-stable (Day 9: caching)."""
        return [{"name": t.name, "description": t.description, "input_schema": t.schema}
                for t in sorted(self.tools.values(), key=lambda t: t.name)]

    def call(self, name: str, args: dict[str, Any], call_id: str) -> dict[str, Any]:
        """Run a tool and return its tool_result block. Never raises: every failure becomes a result the model reads."""
        def result(content: str, error: bool = False) -> dict[str, Any]:
            block = {"type": "tool_result", "tool_use_id": call_id, "content": content}
            if error:
                block["is_error"] = True
            return block

        # TODO(Day 2 lab)
        tool = self.tools[name]            # Day 2 lab: an unknown name raises KeyError and kills the run
        return result(str(tool.fn(**args)))   # a tool error raises too, and nothing is ever truncated
