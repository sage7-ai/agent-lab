import pytest

from agentlab import fake
from agentlab.fake import FakeClient
from agentlab.report import alerts, psi, summarize
from agentlab.run import triage
from agentlab.store import Store
from agentlab.trace import read_spans

from .helpers import settings, task


def _run(tmp_path, task_id, category, escalate=None):
    t = task(task_id)["ticket"]
    script = [fake.tool("set_triage", ticket_id=t["id"], category=category, priority="P2")]
    if escalate:
        script.append(fake.tool("escalate", ticket_id=t["id"], team=escalate, reason="r"))
    script.append(fake.text("done"))
    triage(t, settings(), client=FakeClient(script), store=Store(), trace_path=tmp_path / "t.jsonl")


def test_every_model_call_is_traced_with_genai_attributes(tmp_path):
    _run(tmp_path, "E07", "billing", "billing_ops")
    spans = read_spans(tmp_path / "t.jsonl")
    model = [s for s in spans if s["span"] == "model"]
    assert len(model) == 3
    for s in model:
        for key in ("gen_ai.request.model", "gen_ai.usage.input_tokens", "gen_ai.usage.output_tokens",
                    "cost_usd", "prompt_version", "prompt_sha", "stop_reason"):
            assert key in s
    # Those attributes are what the dashboard is built from: one run, its category, its escalation and its cost.
    s = summarize(spans)
    assert s["runs"] == 1 and s["categories"] == {"billing": 1} and s["escalation_rate"] == 1.0
    assert s["cost_per_run_p50"] == pytest.approx(sum(m["cost_usd"] for m in model))


def test_summary(tmp_path):
    _run(tmp_path, "E07", "billing", "billing_ops")
    _run(tmp_path, "E01", "technical")
    s = summarize(read_spans(tmp_path / "t.jsonl"))
    assert s["runs"] == 2
    assert s["escalation_rate"] == 0.5
    assert s["categories"] == {"billing": 1, "technical": 1}
    assert s["cost_per_run_p50"] > 0


def test_psi():
    same = {"billing": 50, "technical": 50}
    assert psi(same, same) == pytest.approx(0.0)
    assert psi(same, {"billing": 90, "technical": 10}) > psi(same, {"billing": 60, "technical": 40}) > 0


def test_alerts_fire_on_drift_and_cost():
    base = {"categories": {"billing": 50, "technical": 50}}
    cur = {"categories": {"billing": 5, "technical": 95}, "cost_per_run_p95": 0.9, "tool_error_rate": 0.0}
    out = alerts(cur, base)
    assert any("drift" in a for a in out) and any("cost" in a for a in out)
