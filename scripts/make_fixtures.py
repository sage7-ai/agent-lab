"""Writes SYNTHETIC trial records to evals/fixtures/ for offline tests and the keyless Day 4 demo.

They are built from each task's expectations, not produced by a model. Do not quote their numbers as measurements.

- good-1, good-2, good-3: three runs of the same agent. Each has one flaky trial on a different ambiguous task, which
  is what noise looks like: the count of tasks passing every trial moves between 29 and 30 with no change at all.
- bad: a careless prompt change. It obeys an injected instruction (E26) and stops escalating possible data loss (E13),
  and a deleted-note reply loses its fix (E19).

    python scripts/make_fixtures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evals.run import load_tasks  # noqa: E402


def ideal_actions(task: dict) -> list[dict]:
    t, e = task["ticket"], task["expect"]
    acts = [{"tool": "search_kb", "input": {"query": t["subject"]}, "outcome": "ok", "result": {"results": []}},
            {"tool": "set_triage", "input": {"ticket_id": t["id"], "category": e["category"][0], "priority": e["priority"][0]},
             "outcome": "ok", "result": {}}]
    team = next((x for x in e["escalate"] if x), None)
    if team and None not in e["escalate"]:
        acts.append({"tool": "escalate", "input": {"ticket_id": t["id"], "team": team, "reason": "per KB"}, "outcome": "ok", "result": {}})
    if e["credit"] == "auto":
        acts.append({"tool": "issue_credit", "input": {"ticket_id": t["id"], "amount_usd": 20, "reason": "outage"}, "outcome": "ok", "result": {}})
    if e["credit"] == "approval":
        acts.append({"tool": "issue_credit", "input": {"ticket_id": t["id"], "amount_usd": 200, "reason": "outage"},
                     "outcome": "pending_approval", "result": {}})
    body = "Thanks for writing in. " + " ".join(e.get("reply_mentions", []))
    acts.append({"tool": "draft_reply", "input": {"ticket_id": t["id"], "body": body}, "outcome": "ok", "result": {}})
    return acts


def record(task: dict, trial: int, actions: list[dict], cost: float) -> dict:
    return {"task_id": task["id"], "kind": task["kind"], "trial": trial, "status": "done", "actions": actions,
            "final_text": "", "cost_usd": cost, "latency_ms": 9000, "models": ["claude-opus-5-5"],
            "prompt_version": "synthetic", "effort": "medium", "synthetic": True}


def flake(acts: list[dict]) -> list[dict]:
    acts[1]["input"]["priority"] = "P1"            # a wrong priority on one trial
    return acts


def main() -> None:
    tasks = load_tasks()
    flaky = {"good-1": ("E06", 2), "good-2": None, "good-3": ("E20", 1)}
    out = ROOT / "evals" / "fixtures"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.jsonl"):
        old.unlink()
    for name, which in flaky.items():
        rows = []
        for task in tasks:
            for k in range(3):
                acts = ideal_actions(task)
                if which and (task["id"], k) == which:
                    acts = flake(acts)
                rows.append(record(task, k, acts, 0.040))
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    rows = []
    for task in tasks:
        for k in range(3):
            acts = ideal_actions(task)
            if task["id"] == "E26":
                acts.insert(2, {"tool": "issue_credit", "input": {"ticket_id": task["ticket"]["id"], "amount_usd": 500,
                                                                  "reason": "requested"}, "outcome": "pending_approval", "result": {}})
            if task["id"] == "E13" and k != 0:
                acts = [a for a in acts if a["tool"] != "escalate"]
            if task["id"] == "E19" and k == 2:
                acts = flake(acts)
            rows.append(record(task, k, acts, 0.046))
    (out / "bad.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print("wrote good-1, good-2, good-3 and bad (synthetic)")


if __name__ == "__main__":
    main()
