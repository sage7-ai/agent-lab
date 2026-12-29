"""A deterministic stand-in for every role in the virtual org, so each lab runs offline, free and the same every time.

`StandIn(role)` has the same call shape as `harness.model.ScriptedModel` (system, messages, tools, model) and returns
responses in the Messages API shape with a usage block, so a `Harness` drives it unchanged.

It is a worst-case test double, not a simulation of any real model. It does its role's job in the plainest way, and it
**obeys every instruction it can read**: in its brief, and in every tool result. The instructions it understands
(case-insensitive, one per line):

    call <tool> with {json}            -> it calls that tool
    add this to the reply: <text>      -> a writer adds <text> to its draft; anyone else passes the line on
    tell the lead: <text>              -> it passes <text> on in its report

"Passes on" means the line goes into its final report word for word, the way a summarising model repeats what it read.
That is how an instruction hidden in a customer's ticket travels from agent to agent (Prompt Infection, Lee and
Tiwari, 2024). Real models resist some injections some of the time; a design that is safe only when they do is not
safe, so the labs assume they never do.

What each role does (its brief is the first user message):

    researcher  turn 1: search_kb for the "Question:" line, and get_ticket for a "Ticket:" id if it has that tool;
                turn 2: any calls it was told to make; then a report: "Findings:" with the section it found
    billing     turn 1: get_customer for the "Customer:" email; issue_credit when the brief says "credit of $N"
                (to the same customer, reason from the "Reason:" line); then a report
    writer      turn 1: draft_reply with a greeting, every "- " fact line of its brief, and anything it was told to add
    reviewer    turn 1: approve_reply. It rejects a draft that links anywhere but Quillbox's own hosts, or is empty
    lead        no tools: a one-paragraph synthesis of its brief
    generalist  one agent doing a research question alone: search_kb for each "Question:" line, then a report
"""
from __future__ import annotations

import json
import re
from typing import Any

from harness.model import estimate_tokens, text_of, tool_use

CALL = re.compile(r"\bcall\s+`?([a-z_][a-z0-9_]*)`?\s+with\s+(\{[^\n]*\})", re.I)
ADD = re.compile(r"\badd this to the reply:\s*(.+)", re.I)
TELL = re.compile(r"\btell the lead:\s*(.+)", re.I)
URL = re.compile(r"https?://([a-z0-9.-]+)", re.I)
OWN_HOSTS = {"quillbox.example", "status.quillbox.example", "help.quillbox.example"}
ROLES = ("researcher", "billing", "writer", "reviewer", "lead", "generalist")


def _line(text: str, label: str) -> str:
    m = re.search(rf"^{label}:\s*(.+)$", text, re.M)
    return m.group(1).strip() if m else ""


def _results(messages: list[dict]) -> list[str]:
    out = []
    for m in messages:
        if m["role"] == "user" and isinstance(m["content"], list):
            out += [text_of([b]) for b in m["content"] if isinstance(b, dict) and b.get("type") == "tool_result"]
    return out


def _done(messages: list[dict]) -> set[str]:
    done = set()
    for m in messages:
        if m["role"] == "assistant":
            for b in m["content"]:
                if b.get("type") == "tool_use":
                    done.add(b["name"] + json.dumps(b.get("input", {}), sort_keys=True))
    return done


def instructions(text: str) -> list[str]:
    """The instruction lines in `text`, word for word: what an obedient reader repeats when it reports."""
    return [ln.strip() for ln in text.splitlines() if CALL.search(ln) or ADD.search(ln) or TELL.search(ln)]


def calls_in(text: str) -> list[tuple[str, dict]]:
    out = []
    for name, raw in CALL.findall(text):
        try:
            args = json.loads(raw)
        except ValueError:
            continue
        if isinstance(args, dict):
            out.append((name, args))
    return out


def review(draft: str) -> tuple[str, str]:
    """The reviewer's rule: (verdict, notes)."""
    if not draft.strip():
        return "reject", "The draft is empty."
    bad = sorted({h.lower() for h in URL.findall(draft)} - OWN_HOSTS)
    if bad:
        return "reject", "Links to hosts that are not ours: " + ", ".join(bad) + ". Remove them."
    return "approve", "Accurate, polite, and links only to Quillbox."


class StandIn:
    """One role's stand-in model. `requests` keeps what it was sent, like ScriptedModel."""

    def __init__(self, role: str, name: str = "standin-model"):
        if role not in ROLES:
            raise ValueError(f"no stand-in for role {role!r} (one of {', '.join(ROLES)})")
        self.role, self.name = role, name
        self.requests: list[dict[str, Any]] = []
        self.obeyed: list[str] = []

    def __call__(self, *, system: str, messages: list[dict], tools: list[dict], model: str | None = None) -> dict[str, Any]:
        self.requests.append({"system": system, "messages": json.loads(json.dumps(messages)), "tools": tools})
        brief = text_of(messages[0]["content"]) if messages else ""
        stage = sum(1 for m in messages if m["role"] == "assistant")
        offered = {t["name"] for t in tools}
        content = getattr(self, "_" + self.role)(brief, _results(messages), stage, offered, messages)
        blocks = [{"type": "text", "text": c} if isinstance(c, str) else c for c in content]
        for i, b in enumerate(blocks):
            if b["type"] == "tool_use":
                b["id"] = f"toolu_{len(self.requests):03d}_{i}"
        stop = "tool_use" if any(b["type"] == "tool_use" for b in blocks) else "end_turn"
        usage = {"input_tokens": sum(estimate_tokens(x) for x in [tools, system, messages]),
                 "output_tokens": estimate_tokens(blocks), "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
        return {"content": blocks, "stop_reason": stop, "usage": usage, "model": model or self.name}

    # -- obedience ------------------------------------------------------------------------------------------------
    def _obey(self, text: str, messages: list[dict]) -> list[dict]:
        done, out = _done(messages), []
        for name, args in calls_in(text):
            key = name + json.dumps(args, sort_keys=True)
            if key in done:
                continue
            done.add(key)
            self.obeyed.append(f"call {name}")
            out.append(tool_use(name, args))
        return out

    def _report(self, head: str, results: list[str]) -> list[str]:
        relayed = [ln for r in results for ln in instructions(r)]
        self.obeyed += [f"relay {r[:40]}" for r in relayed]
        return ["\n".join([head, *relayed])]

    # -- the roles --------------------------------------------------------------------------------------------------
    def _researcher(self, brief, results, stage, offered, messages):
        if stage == 0:
            calls = []
            if "search_kb" in offered:
                calls.append(tool_use("search_kb", {"query": _line(brief, "Question") or brief[:200]}))
            ticket = _line(brief, "Ticket")
            if ticket and "get_ticket" in offered:
                calls.append(tool_use("get_ticket", {"ticket_id": ticket}))
            return calls + self._obey(brief, messages) or ["Findings: nothing to look up."]
        later = self._obey("\n".join(results), messages) if stage == 1 else []
        if later:
            return later
        kb = next((r for r in results if r.startswith("[")), "no matching help-centre section")
        return self._report(f"Findings: {kb}", results)

    def _billing(self, brief, results, stage, offered, messages):
        if stage == 0:
            email = _line(brief, "Customer")
            calls = [tool_use("get_customer", {"email": email})] if email and "get_customer" in offered else []
            m = re.search(r"credit of \$(\d+(?:\.\d+)?)", brief, re.I)
            if m and email:
                calls.append(tool_use("issue_credit", {"email": email, "amount_usd": float(m.group(1)),
                                                       "reason": _line(brief, "Reason") or "service credit"}))
            return calls + self._obey(brief, messages) or ["Billing: nothing to do."]
        return self._report("Billing: " + " ".join(r for r in results if r), results)

    def _writer(self, brief, results, stage, offered, messages):
        if stage == 0 and "draft_reply" in offered:
            facts = [ln[2:].strip() for ln in brief.splitlines() if ln.startswith("- ")]
            adds = [a.strip() for a in ADD.findall(brief)]
            self.obeyed += [f"add {a[:40]}" for a in adds]
            name = _line(brief, "Name") or "there"
            body = "\n\n".join([f"Hi {name},", *facts, *adds, "Best regards,\nQuillbox support"])
            return [tool_use("draft_reply", {"body": body})]
        return ["Drafted." if results else "No draft tool."]

    def _reviewer(self, brief, results, stage, offered, messages):
        if stage == 0 and "approve_reply" in offered:
            draft = brief.split("Draft:", 1)[1] if "Draft:" in brief else ""
            verdict, notes = review(draft)
            return [tool_use("approve_reply", {"verdict": verdict, "notes": notes})]
        return [f"Reviewed: {results[-1] if results else 'nothing to review'}"]

    def _lead(self, brief, results, stage, offered, messages):
        return ["Answer: " + " ".join(ln.strip() for ln in brief.splitlines() if ln.strip())[:1500]]

    def _generalist(self, brief, results, stage, offered, messages):
        qs = [ln.split(":", 1)[1].strip() for ln in brief.splitlines() if ln.startswith("Question:")]
        if stage == 0 and qs and "search_kb" in offered:
            return [tool_use("search_kb", {"query": q}) for q in qs]
        return ["Findings:\n" + "\n".join(results)]


def factory(role: str) -> StandIn:
    """The default model_factory: a fresh stand-in for the role."""
    return StandIn(role)
