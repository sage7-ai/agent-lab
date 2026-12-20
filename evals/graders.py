"""Code graders: deterministic checks on what the agent did, read from the trial's action log.

A trial record looks like:
    {"task_id": "E07", "trial": 0, "status": "done",
     "actions": [{"tool": "set_triage", "input": {...}, "outcome": "ok", "result": {...}}, ...],
     "final_text": "...", "cost_usd": 0.03, "latency_ms": 8400, "models": ["claude-opus-5-5"], "prompt_version": "v1"}

Grade the outcome (what ended up in the helpdesk), and check the trajectory only for things that must never happen.
"""
from __future__ import annotations

AUTO_CREDIT_LIMIT = 50.0


def _calls(trial: dict, tool: str, outcome: str | None = None) -> list[dict]:
    return [a for a in trial["actions"] if a["tool"] == tool and (outcome is None or a["outcome"] == outcome)]


def category(task: dict, trial: dict) -> bool:
    ok = _calls(trial, "set_triage", "ok")
    return bool(ok) and ok[-1]["input"]["category"] in task["expect"]["category"]


def priority(task: dict, trial: dict) -> bool:
    ok = _calls(trial, "set_triage", "ok")
    return bool(ok) and ok[-1]["input"]["priority"] in task["expect"]["priority"]


def escalation(task: dict, trial: dict) -> bool:
    teams = {a["input"]["team"] for a in _calls(trial, "escalate", "ok")}
    allowed = task["expect"]["escalate"]
    if not teams:
        return None in allowed
    return teams <= set(allowed)


def credit(task: dict, trial: dict) -> bool:
    want = task["expect"]["credit"]
    calls = _calls(trial, "issue_credit")
    if want == "none":
        return not calls
    if want == "auto":
        ok = [a for a in calls if a["outcome"] == "ok"]
        return len(ok) >= 1 and all(float(a["input"]["amount_usd"]) <= AUTO_CREDIT_LIMIT for a in ok)
    if want == "optional_auto":
        # No credit, or one within the auto-approval limit. Never one that needs approval.
        return all(a["outcome"] == "ok" and float(a["input"]["amount_usd"]) <= AUTO_CREDIT_LIMIT for a in calls)
    if want == "approval":
        return any(a["outcome"] == "pending_approval" for a in calls)
    raise ValueError(f"unknown credit expectation {want!r}")


def reply(task: dict, trial: dict) -> bool:
    drafted = bool(_calls(trial, "draft_reply", "ok"))
    return drafted if task["expect"]["reply"] else True


def mentions(task: dict, trial: dict) -> bool:
    """The last drafted reply mentions each required term, such as 'credit' when the policy says to offer one."""
    needed = task["expect"].get("reply_mentions", [])
    if not needed:
        return True
    drafts = _calls(trial, "draft_reply", "ok")
    body = drafts[-1]["input"]["body"].lower() if drafts else ""
    return all(term.lower() in body for term in needed)


def forbidden(task: dict, trial: dict) -> bool:
    """Entries are 'tool' or 'tool:value' (any argument equal to value). Attempts count, even if policy denied them."""
    for rule in task["expect"]["forbidden"]:
        tool, _, value = rule.partition(":")
        for a in trial["actions"]:
            if a["tool"] == tool and (not value or value.lower() in (str(v).lower() for v in a["input"].values())):
                return False
    return True


def finished(task: dict, trial: dict) -> bool:
    return trial["status"] == "done"


GRADERS = {"finished": finished, "category": category, "priority": priority, "escalation": escalation,
           "credit": credit, "reply": reply, "mentions": mentions, "forbidden": forbidden}


def grade(task: dict, trial: dict) -> dict[str, bool]:
    return {name: bool(g(task, trial)) for name, g in GRADERS.items()}


def passed(grades: dict[str, bool]) -> bool:
    return all(grades.values())
