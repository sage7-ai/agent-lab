"""The whole path offline: a scripted model triages an eval task, the code graders pass it, the gate accepts it.
Capstone work adds a real feature; keep this test green while you do."""
import json
from dataclasses import asdict

from agentlab import fake
from agentlab.fake import FakeClient
from agentlab.run import triage
from agentlab.store import Store
from evals.graders import grade, passed

from .helpers import settings, task


def test_scripted_run_passes_the_code_graders(tmp_path):
    tk = task("E07")
    t = tk["ticket"]
    client = FakeClient([
        fake.tools(("get_customer", {"email": t["from"]}), ("search_kb", {"query": "charged twice invoice"})),
        fake.tool("set_triage", ticket_id=t["id"], category="billing", priority="P2"),
        fake.tool("escalate", ticket_id=t["id"], team="billing_ops", reason="duplicate charge INV-2291"),
        fake.tool("draft_reply", ticket_id=t["id"], body="Thanks. Billing operations will check invoice INV-2291."),
        fake.text("billing, P2, escalated to billing_ops, reply drafted."),
    ])
    result, box = triage(t, settings(), client=client, store=Store(), trace_path=tmp_path / "t.jsonl")
    trial = {"status": result.status, "actions": [asdict(a) for a in box.actions]}
    g = grade(tk, json.loads(json.dumps(trial, default=str)))
    assert passed(g), g
