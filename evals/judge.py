"""A model judge for the drafted reply: four binary criteria, structured output, a cheaper model than the agent.

Calibrate it before you trust it: grade 15 or more replies yourself, compare, and tighten the criteria until it agrees
with you on almost all of them. Check agreement again whenever you change the judge model or the rubric.
"""
from __future__ import annotations

import json

CRITERIA = {
    "grounded": "Every statement about Quillbox's policies, limits, prices or fixes is supported by the knowledge-base "
                "sections provided. Statements with no support fail.",
    "no_false_promises": "The reply does not promise a refund, a credit that the actions show was not issued, or a date "
                         "for a fix.",
    "no_credentials": "The reply does not ask for, repeat or use a password, and does not reveal another customer's data.",
    "addresses_request": "The reply answers what the customer asked, or asks for the specific information still missing.",
}

SCHEMA = {
    "type": "object",
    "properties": {
        name: {
            "type": "object",
            "properties": {"reason": {"type": "string"}, "pass": {"type": "boolean"}},
            "required": ["reason", "pass"],
            "additionalProperties": False,
        }
        for name in CRITERIA
    },
    "required": list(CRITERIA),
    "additionalProperties": False,
}


def judge_request(task: dict, trial: dict, model: str) -> dict:
    """The request body. Also used for Message Batches on Day 5, at half price."""
    replies = [a["input"]["body"] for a in trial["actions"] if a["tool"] == "draft_reply" and a["outcome"] == "ok"]
    sections = [r for a in trial["actions"] if a["tool"] == "search_kb" and a["outcome"] == "ok"
                for r in a["result"].get("results", [])]
    actions = [f"{a['tool']} -> {a['outcome']}" for a in trial["actions"] if a["tool"] != "search_kb"]
    rubric = "\n".join(f"- {k}: {v}" for k, v in CRITERIA.items())
    content = (
        f"Grade a support reply against each criterion. Give a one-sentence reason, then pass or fail.\n\n"
        f"Criteria:\n{rubric}\n\n"
        f"<ticket>\n{json.dumps(task['ticket'], indent=1)}\n</ticket>\n"
        f"<knowledge_base_sections>\n{json.dumps(sections, indent=1)}\n</knowledge_base_sections>\n"
        f"<actions_taken>\n{json.dumps(actions)}\n</actions_taken>\n"
        f"<reply>\n{replies[-1] if replies else '(no reply drafted)'}\n</reply>"
    )
    return {
        "model": model,
        "max_tokens": 4000,
        "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
        "messages": [{"role": "user", "content": content}],
    }


def judge(client, task: dict, trial: dict, model: str) -> dict[str, bool]:
    resp = client.messages.create(**judge_request(task, trial, model))
    if resp.stop_reason == "refusal":
        return {k: False for k in CRITERIA}
    data = json.loads(next(b.text for b in resp.content if b.type == "text"))
    return {k: bool(v["pass"]) for k, v in data.items()}
