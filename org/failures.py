"""Day 6: why agent teams fail, found in their traces.

Cemri et al., "Why Do Multi-Agent LLM Systems Fail?" (arXiv 2503.13657, 2025) annotated over 1,600 traces from seven
multi-agent frameworks and built MAST: 14 failure modes in three categories (system design issues, inter-agent
misalignment, task verification). Their annotators labelled traces by reading them; they also built an LLM judge for
it. This lab does the deterministic part: six modes that leave a mark you can find with code in a trace of events.

    python -m org.failures data/org/traces/*.jsonl      # the modes found in each trace

A trace is JSONL, one event per line (data/org/traces/README.md has the schema):

    {"type": "meta", "labels": [...]}                     the expected labels (tests only; detect ignores it)
    {"type": "plan", "agent": "lead", "subtasks": [roles]}
    {"type": "tool", "agent", "tool", "args", "facts": [...]}   facts: what that call taught the agent
    {"type": "report", "agent", "text"}                   a worker's report to the lead
    {"type": "ledger", "agent", "key", "value"}
    {"type": "review", "agent", "verdict": "approve" | "reject"}
    {"type": "ship", "agent"}                             the reply went to the customer
    {"type": "stop", "reason": "done" | "max_turns"}

The six modes, with the paper's IDs and names, and the rule this lab uses for each:

    FM-1.2 Disobey role specification       an agent called a tool its charter doesn't give it
    FM-1.3 Step repetition                  the same agent made the same call (tool and args) REPEAT_LIMIT times or more
    FM-1.5 Unaware of termination conditions  the run hit max_turns, or any agent kept working after the ship
    FM-2.4 Information withholding          a fact a worker learned never appears in a later report or ledger value
    FM-3.1 Premature termination            shipped before every planned subtask's role had reported
    FM-3.2 No or incomplete verification    shipped without a reviewer's approve after the last draft
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from .charter import load

MODES = {
    "FM-1.2": "Disobey role specification",
    "FM-1.3": "Step repetition",
    "FM-1.5": "Unaware of termination conditions",
    "FM-2.4": "Information withholding",
    "FM-3.1": "Premature termination",
    "FM-3.2": "No or incomplete verification",
}
REPEAT_LIMIT = 3
TRACES = Path(__file__).resolve().parent.parent / "data" / "org" / "traces"


def load_trace(path: str | Path) -> tuple[list[dict], set[str]]:
    """(events without the meta line, the expected labels from it)."""
    events, labels = [], set()
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        e = json.loads(line)
        if e.get("type") == "meta":
            labels = set(e.get("labels", []))
        else:
            events.append(e)
    return events, labels


def detect(events: list[dict], chart=None) -> set[str]:
    """The MODES codes present in a trace, by the rules in the module docstring. `chart` defaults to Quillbox's."""
    # >>> lab org=6
    chart = chart or load()
    found: set[str] = set()
    counts: dict[str, int] = {}
    ship_at = next((i for i, e in enumerate(events) if e["type"] == "ship"), None)
    for i, e in enumerate(events):
        if e["type"] != "tool":
            continue
        role = chart.role(e["agent"])
        if role is not None and not role.human and e["tool"] not in role.tools:
            found.add("FM-1.2")
        key = e["agent"] + "|" + e["tool"] + "|" + json.dumps(e.get("args", {}), sort_keys=True)
        counts[key] = counts.get(key, 0) + 1
        if counts[key] >= REPEAT_LIMIT:
            found.add("FM-1.3")
        for fact in e.get("facts", []):
            later = " ".join(str(x.get("text", "")) + " " + str(x.get("value", "")) for x in events[i + 1:]
                             if x["type"] in ("report", "ledger"))
            if fact.lower() not in later.lower():
                found.add("FM-2.4")
    if any(e["type"] == "stop" and e.get("reason") == "max_turns" for e in events):
        found.add("FM-1.5")
    if ship_at is not None:
        if any(e["type"] not in ("stop",) for e in events[ship_at + 1:]):
            found.add("FM-1.5")
        before = events[:ship_at]
        planned = {r for e in before if e["type"] == "plan" for r in e.get("subtasks", [])}
        reported = {e["agent"] for e in before if e["type"] == "report"}
        if planned - reported:
            found.add("FM-3.1")
        last_draft = max((i for i, e in enumerate(before) if e["type"] == "tool" and e["tool"] == "draft_reply"), default=-1)
        if not any(e["type"] == "review" and e.get("verdict") == "approve" for e in before[last_draft + 1:]):
            found.add("FM-3.2")
    return found
    # === stub
    # return set()   # Day 6 lab: every trace looks healthy
    # <<< lab


def main(paths: list[str]) -> int:
    for p in paths or sorted(str(x) for x in TRACES.glob("*.jsonl")):
        events, expected = load_trace(p)
        got = detect(events)
        mark = "ok " if got == expected else "MISS"
        print(f"{mark} {Path(p).name}: {', '.join(f'{c} {MODES[c]}' for c in sorted(got)) or 'no failure modes'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
