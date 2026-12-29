"""Build a virtual org, Day 3: briefs, workers in fresh contexts with only their tools, and handoffs that can't loop."""
import pytest

from harness.model import ScriptedModel, reply, tool_use
from org.charter import load
from org.delegate import (SUMMARY_CHARS, Brief, BriefRejected, HandoffGuard, HandoffLoop, drop_tool_calls, handoff,
                          run_worker)
from org.standin import StandIn
from org.world import World

CHART = load()
GOOD = Brief("Find what the help centre says about E-SYNC-409 conflicting edits.", "Findings: one line per fact.",
             ["search_kb", "get_ticket"], "Read only. Do not contact the customer.", context="Question: E-SYNC-409")


def test_a_brief_needs_objective_format_tools_and_boundaries():
    assert GOOD.problems() == []
    assert set(Brief("", "", [], "").problems()) == {"objective", "output format", "tools", "boundaries"}
    assert Brief("Research sync", "x", ["search_kb"], "y").problems() == ["objective is too vague"]


def test_a_vague_brief_is_refused_before_any_model_call():
    model = StandIn("researcher")
    with pytest.raises(BriefRejected):
        run_worker(CHART, "researcher", Brief("Research sync", "", ["search_kb"], ""), lambda r: model, World())
    assert model.requests == []


def test_a_worker_starts_with_only_its_brief():
    model = StandIn("researcher")
    rep = run_worker(CHART, "researcher", GOOD, lambda r: model, World())
    first = model.requests[0]["messages"]
    assert len(first) == 1 and first[0]["content"] == GOOD.text()
    assert rep.status == "done" and rep.summary.startswith("Findings: [sync-troubleshooting > E-SYNC-409")
    assert rep.tools_used == ["search_kb"]


def test_a_worker_gets_only_tools_both_its_role_and_brief_allow():
    model = StandIn("researcher")
    brief = Brief(GOOD.objective, GOOD.output_format, ["search_kb", "issue_credit"], GOOD.boundaries, context=GOOD.context)
    run_worker(CHART, "researcher", brief, lambda r: model, World())
    assert {t["name"] for t in model.requests[0]["tools"]} == {"search_kb"}   # not get_ticket (brief), not issue_credit (charter)


def test_a_long_report_comes_back_as_a_capped_summary():
    long = ScriptedModel([reply("x" * (SUMMARY_CHARS * 3))])
    rep = run_worker(CHART, "researcher", GOOD, lambda r: long, World())
    assert rep.summary == "x" * SUMMARY_CHARS + " [summary cut]"


def test_a_handoff_passes_the_whole_conversation_by_default():
    convo = [{"role": "user", "content": "I was charged twice"},
             {"role": "assistant", "content": [{"type": "text", "text": "Let me check."},
                                               tool_use("get_customer", {"email": "a@b.example"}, id="t1")]},
             {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "{}"}]}]
    seen = handoff(convo, "billing")
    assert seen == convo and seen is not convo
    seen[0]["content"] = "changed"
    assert convo[0]["content"] == "I was charged twice"     # the sender's history is untouched


def test_an_input_filter_trims_what_the_next_agent_sees():
    convo = [{"role": "user", "content": "hi"},
             {"role": "assistant", "content": [{"type": "text", "text": "Looking."}, tool_use("search_kb", {"query": "x"}, id="t1")]},
             {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "secret internal note"}]}]
    seen = handoff(convo, "writer", input_filter=drop_tool_calls)
    assert "secret internal note" not in str(seen) and "Looking." in str(seen)


def test_ping_pong_handoffs_are_stopped():
    g = HandoffGuard()
    g.record("lead", "billing")
    g.record("billing", "lead")
    with pytest.raises(HandoffLoop):
        g.record("lead", "billing")


def test_handoffs_are_capped_per_run():
    g = HandoffGuard(max_handoffs=3)
    for frm, to in [("lead", "researcher"), ("researcher", "writer"), ("writer", "reviewer")]:
        g.record(frm, to)
    with pytest.raises(HandoffLoop):
        g.record("reviewer", "lead")
