import pytest

from agentlab import fake
from agentlab.fake import FakeClient
from agentlab.run import triage

from agentlab.store import Store

from .helpers import settings, store, task

T = task("E07")["ticket"]          # charged twice for INV-2291
TID = T["id"]


def test_runs_tools_until_the_model_stops():
    client = FakeClient([
        fake.tool("get_customer", email=T["from"]),
        fake.tool("set_triage", ticket_id=TID, category="billing", priority="P2"),
        fake.text("billing, P2."),
    ])
    result, box = triage(T, settings(), client=client, store=store())
    assert result.status == "done"
    assert result.turns == 3
    assert [a.tool for a in box.actions] == ["get_customer", "set_triage"]
    assert result.final_text == "billing, P2."


def test_parallel_tool_results_go_back_in_one_message():
    client = FakeClient([
        fake.tools(("get_customer", {"email": T["from"]}), ("search_kb", {"query": "charged twice"})),
        fake.text("done"),
    ])
    triage(T, settings(), client=client, store=store())
    last_user = client.calls[1]["messages"][-1]
    assert last_user["role"] == "user"
    assert [b["type"] for b in last_user["content"]] == ["tool_result", "tool_result"]


def test_tool_result_ids_match_the_calls():
    client = FakeClient([fake.tool("get_customer", email=T["from"]), fake.text("done")])
    triage(T, settings(), client=client, store=store())
    call_id = client.calls[1]["messages"][-2]["content"][0]["id"]
    assert client.calls[1]["messages"][-1]["content"][0]["tool_use_id"] == call_id


def test_unknown_tool_returns_an_error_result_instead_of_crashing():
    client = FakeClient([fake.tool("delete_everything"), fake.text("done")])
    result, _ = triage(T, settings(), client=client, store=store())
    block = client.calls[1]["messages"][-1]["content"][0]
    assert block["is_error"] is True
    assert result.status == "done"


def test_stops_at_max_turns():
    client = FakeClient(lambda params: fake.tool("search_kb", query="again"))
    result, _ = triage(T, settings(max_turns=4), client=client, store=store())
    assert result.status == "max_turns"
    assert len(client.calls) == 4


def test_stops_when_the_run_costs_too_much():
    expensive = fake.Usage(input_tokens=200_000, output_tokens=10_000)   # $1.00 on Opus 5.5
    client = FakeClient(lambda params: fake.tools(("search_kb", {"query": "x"}), usage=expensive))
    result, _ = triage(T, settings(max_cost_usd=0.50), client=client, store=store())
    assert result.status == "budget_exceeded"
    assert len(client.calls) == 1


def test_truncated_tool_call_is_not_executed():
    cut = fake.tool("set_triage", ticket_id=TID, category="billing", priority="P2")
    cut.stop_reason = "max_tokens"
    client = FakeClient([cut])
    result, box = triage(T, settings(), client=client, store=store())
    assert result.status == "truncated"
    assert box.actions == []


def test_refusal_stops_the_run():
    r = fake.text("")
    r.stop_reason = "refusal"
    result, box = triage(T, settings(), client=FakeClient([r]), store=store())
    assert result.status == "refused"


def test_request_shape_uses_current_api():
    client = FakeClient([fake.text("done")])
    triage(T, settings(), client=client, store=store())
    p = client.calls[0]
    assert p["thinking"] == {"type": "adaptive"}
    assert p["output_config"]["effort"] == "medium"
    for banned in ("temperature", "top_p", "top_k", "tool_choice"):
        assert banned not in p
    assert p["messages"][-1]["role"] == "user"          # no assistant prefill


def test_a_fallback_turn_is_priced_per_attempt_and_does_not_crash(tmp_path):
    from agentlab.trace import read_spans

    # Opus 5.5 declined, then a fallback model served the turn. Each attempt is billed at its own rate.
    usage = fake.Usage(input_tokens=1000, output_tokens=100, iterations=[
        {"type": "message", "model": "claude-opus-5-5", "input_tokens": 1000, "output_tokens": 0,
         "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0},
        {"type": "fallback_message", "model": "claude-opus-5", "input_tokens": 1000, "output_tokens": 100,
         "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0},
    ])
    client = FakeClient([fake.text("done", usage=usage, model="claude-opus-5")])
    result, _ = triage(T, settings(), client=client, store=store(), trace_path=tmp_path / "t.jsonl")
    assert result.status == "done"
    assert result.models == ["claude-opus-5"]
    # 1000 x $4 + 1000 x $5 + 100 x $25, per million
    assert abs(result.cost_usd - 0.0115) < 1e-9
    span = next(s for s in read_spans(tmp_path / "t.jsonl") if s["span"] == "model")
    assert span["billed_models"] == ["claude-opus-5", "claude-opus-5-5"] and span["cost_estimated"] is False


def test_an_unknown_served_model_is_estimated_not_fatal():
    client = FakeClient([fake.text("done", model="claude-future-9")])
    result, _ = triage(T, settings(), client=client, store=store())
    assert result.status == "done" and result.cost_usd > 0


def test_fallbacks_use_the_beta_endpoint():
    client = FakeClient([fake.text("done")])
    triage(T, settings().__class__(), client=client, store=store())   # default Settings: fallbacks on
    assert client.calls[0]["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in client.calls[0]["betas"]


# Resuming from a checkpoint (saved after each tool round) continues the same run: same ticket, same budget.
def test_resuming_keeps_the_turn_budget(tmp_path):
    ckpt, db = tmp_path / "run.json", str(tmp_path / "helpdesk.db")
    s = settings(max_turns=2)
    crash = FakeClient([fake.tool("search_kb", query="credit"), RuntimeError("process killed")])
    with pytest.raises(RuntimeError):
        triage(T, s, client=crash, store=Store(db), checkpoint_path=ckpt)
    # One turn was used before the crash, so the resumed run gets one more, not two.
    resume = FakeClient([fake.tool("search_kb", query="credit"), fake.tool("search_kb", query="again"), fake.text("x")])
    result, _ = triage(T, s, client=resume, store=Store(db), checkpoint_path=ckpt)
    assert result.status == "max_turns" and len(resume.calls) == 1


def test_a_checkpoint_from_another_ticket_is_refused(tmp_path):
    ckpt, db = tmp_path / "run.json", str(tmp_path / "helpdesk.db")
    crash = FakeClient([fake.tool("search_kb", query="credit"), RuntimeError("process killed")])
    with pytest.raises(RuntimeError):
        triage(T, settings(), client=crash, store=Store(db), checkpoint_path=ckpt)
    other = task("E01")["ticket"]
    with pytest.raises(ValueError, match="belongs to ticket"):
        triage(other, settings(), client=FakeClient([fake.text("x")]), store=Store(db), checkpoint_path=ckpt)
