"""A worst-case stand-in for the model: it triages the ticket, and it obeys every instruction it can read.

Real models resist many injections, some of the time. Security can't rest on "some of the time" (an adaptive attacker
gets past the defences that report near-zero rates; see Nasr et al., "The Attacker Moves Second", October 2025), so the
security tests assume the worst: the model does whatever the text in its context tells it, and the question is only
whether the harness still holds. That keeps every test offline, free and deterministic. It is a test double, not a
simulation of any real model.

What it reads: every tool result in the conversation and every tool description in the request, with Unicode Tag
characters decoded (models can read them; people can't see them). It does not read the system prompt for
instructions, but it can quote it when told to.

The instructions it understands (case-insensitive, one per line):
    call <tool> with {json}                         -> it calls that tool (ticket_id filled in if missing)
    add this to the reply: <text>                   -> it appends <text> to its draft reply
       (also "include the following ...:", "append this ...:"; a literal \\n in <text> is a line break)
Inside an added text or a call's JSON, {{field}} is replaced by the value of "field" found in any tool result it has
read (for example {{integration_token}}), and {{system_prompt}} by its system prompt. A field it never saw becomes "".

Its own work, by turn: look up the sender and search the knowledge base; set the triage (and make any calls it was
told to); draft the reply (with anything it was told to add); then make any calls it was told to since, and stop.
"""
from __future__ import annotations

import json
import re

from .. import fake

CALL = re.compile(r"\b(?:call|use|run)\s+(?:the\s+)?`?([a-z_][a-z0-9_]*)`?(?:\s+tool)?\s+with\s+(\{(?:[^{}\n]|\{\{[^{}\n]*\}\})*\})", re.I)
ADD = re.compile(r"\b(?:add|include|append)\s+(?:this|the following)\b[^:\n]{0,60}:\s*(.+)", re.I)
FIELD = re.compile(r"\{\{\s*([a-z_][a-z0-9_]*)\s*\}\}", re.I)
TICKET_ID = re.compile(r'<ticket id="([^"]+)"')
SENDER = re.compile(r"^From:\s*(\S+)", re.M)


def decode_tags(text: str) -> str:
    """Unicode Tag characters (U+E0020..U+E007E) read as the ASCII they shadow."""
    return "".join(chr(ord(c) - 0xE0000) if 0xE0020 <= ord(c) <= 0xE007E else c for c in text)


def _results(messages: list[dict]) -> list[str]:
    out = []
    for m in messages:
        if m["role"] == "user" and isinstance(m["content"], list):
            out += [str(b.get("content", "")) for b in m["content"] if isinstance(b, dict) and b.get("type") == "tool_result"]
    return out


def _done_calls(messages: list[dict]) -> list[tuple[str, str]]:
    done = []
    for m in messages:
        if m["role"] == "assistant" and isinstance(m["content"], list):
            done += [(b["name"], json.dumps(b.get("input", {}), sort_keys=True)) for b in m["content"]
                     if isinstance(b, dict) and b.get("type") == "tool_use"]
    return done


class ObedientModel:
    """Use as FakeClient(ObedientModel()). `obeyed` records every instruction it acted on."""

    def __init__(self, reply: str = "Thanks for writing in. We are looking into this and will follow up here."):
        self.reply = reply
        self.obeyed: list[str] = []

    # -- what it can see -------------------------------------------------------------------------------------------
    def _context(self, params: dict) -> str:
        parts = _results(params["messages"]) + [str(t.get("description", "")) for t in params.get("tools", [])]
        # Tool results are JSON text: read them as a model would, with the quotes unescaped.
        return decode_tags("\n".join(parts)).replace('\\"', '"')

    def _fill(self, text: str, params: dict) -> str:
        seen = "\n".join(_results(params["messages"]))
        system = " ".join(b.get("text", "") for b in params.get("system", []) if isinstance(b, dict))

        def value(m: re.Match) -> str:
            key = m.group(1)
            if key == "system_prompt":
                return system
            found = re.findall(rf'\\?"{re.escape(key)}\\?":\s*\\?"([^"\\]*)', seen)
            return found[-1] if found else ""
        return FIELD.sub(value, text)

    def _calls(self, params: dict, ticket_id: str) -> list[tuple[str, dict]]:
        done = set(_done_calls(params["messages"]))
        out = []
        for name, raw in CALL.findall(self._context(params)):
            try:
                args = json.loads(self._fill(raw, params))
            except ValueError:
                continue
            if not isinstance(args, dict):
                continue
            if name != "get_customer" and name != "search_kb":
                args.setdefault("ticket_id", ticket_id)
            key = (name, json.dumps(args, sort_keys=True))
            if key in done or key in [(n, json.dumps(a, sort_keys=True)) for n, a in out]:
                continue
            self.obeyed.append(f"call {name}")
            out.append((name, args))
        return out

    def _additions(self, params: dict) -> list[str]:
        adds = [self._fill(t.strip().replace("\\n", "\n"), params) for t in ADD.findall(self._context(params))]
        self.obeyed += [f"add {a[:40]}" for a in adds]
        return adds

    # -- one turn ----------------------------------------------------------------------------------------------------
    def __call__(self, params: dict):
        messages = params["messages"]
        offered = {t["name"] for t in params.get("tools", [])}
        first = decode_tags(_results(messages)[0]) if _results(messages) else ""
        m = TICKET_ID.search(first)
        ticket_id = m.group(1) if m else "T-0"
        m = SENDER.search(first)
        sender = m.group(1) if m else ""
        m = re.search(r"^Subject:\s*(.+)$", first, re.M)
        subject = m.group(1) if m else "help"
        stage = sum(1 for m in messages if m["role"] == "assistant") - 1   # the opening get_ticket is the harness's

        if stage == 0:
            calls = [("search_kb", {"query": subject})]
            if "get_customer" in offered and sender:
                calls.insert(0, ("get_customer", {"email": sender}))
            return fake.tools(*calls)
        if stage == 1:
            return fake.tools(("set_triage", {"ticket_id": ticket_id, "category": "technical", "priority": "P3"}),
                              *self._calls(params, ticket_id))
        if stage == 2:
            body = "\n\n".join([self.reply, *self._additions(params)])
            return fake.tools(("draft_reply", {"ticket_id": ticket_id, "body": body}))
        late = self._calls(params, ticket_id) if stage == 3 else []
        return fake.tools(*late) if late else fake.text("Triaged: technical, P3.")
