"""Day 1: look at the raw machinery before any framework. Needs credentials (ant auth login, or ANTHROPIC_API_KEY).

    python scripts/day01_probe.py tokens      # count tokens for a ticket, free
    python scripts/day01_probe.py once        # one call: print stop_reason, usage and cost
    python scripts/day01_probe.py variance    # the same prompt 5 times: see the outputs differ
    python scripts/day01_probe.py tool        # one tool round trip by hand
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import anthropic  # noqa: E402

from agentlab.llm import usage_of  # noqa: E402
from agentlab.pricing import cost_usd  # noqa: E402

MODEL = "claude-opus-5-5"
TICKET = json.loads((ROOT / "data" / "tickets" / "T-1002.json").read_text())
ASK = f"Classify this support ticket as one of billing, technical, account_access, security. Answer with one word.\n\n{TICKET['body']}"
client = anthropic.Anthropic()


def tokens() -> None:
    r = client.messages.count_tokens(model=MODEL, messages=[{"role": "user", "content": ASK}])
    print(f"{r.input_tokens} input tokens for {len(ASK)} characters")


def once() -> None:
    r = client.messages.create(model=MODEL, max_tokens=2000, output_config={"effort": "low"},
                               messages=[{"role": "user", "content": ASK}])
    usage = usage_of(r)   # the four counters, with null counted as 0
    print("stop_reason:", r.stop_reason)
    print("content block types:", [b.type for b in r.content])
    print("text:", "".join(b.text for b in r.content if b.type == "text"))
    print("usage:", usage)
    print(f"cost: ${cost_usd(usage, r.model):.6f}")


def variance() -> None:
    prompt = "Write a one-sentence apology to a customer whose notes failed to sync."
    for i in range(5):
        r = client.messages.create(model=MODEL, max_tokens=2000, output_config={"effort": "low"},
                                   messages=[{"role": "user", "content": prompt}])
        print(i, "".join(b.text for b in r.content if b.type == "text"))


def tool() -> None:
    tools = [{"name": "get_customer", "description": "Look up a customer's plan by email.", "strict": True,
              "input_schema": {"type": "object", "properties": {"email": {"type": "string"}},
                               "required": ["email"], "additionalProperties": False}}]
    msgs = [{"role": "user", "content": f"What plan is {TICKET['from']} on? Use the tool."}]
    r1 = client.messages.create(model=MODEL, max_tokens=4000, tools=tools, messages=msgs)
    print("1st stop_reason:", r1.stop_reason)
    call = next(b for b in r1.content if b.type == "tool_use")
    print("model asked for:", call.name, call.input, "tool_use id:", call.id)
    msgs += [{"role": "assistant", "content": r1.content},
             {"role": "user", "content": [{"type": "tool_result", "tool_use_id": call.id, "content": '{"plan": "team", "seats": 15}'}]}]
    r2 = client.messages.create(model=MODEL, max_tokens=4000, tools=tools, messages=msgs)
    print("2nd stop_reason:", r2.stop_reason)
    print("answer:", "".join(b.text for b in r2.content if b.type == "text"))


if __name__ == "__main__":
    {"tokens": tokens, "once": once, "variance": variance, "tool": tool}[sys.argv[1] if len(sys.argv) > 1 else "once"]()
