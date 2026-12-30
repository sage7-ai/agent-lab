"""Build a virtual org, Day 10: the same org on local and open-weight models, behind a gateway, measured.

The model profiles are illustrative (data/org/models.json): invented numbers, offline and the same every run."""
import json

import pytest

from org.gateway import (Gateway, ToolCallError, check_routes, choose_mix, load_routes, parse_tool_calls, rank_passing,
                         run_mix, sweep, usd_per_mtok)
from org.profiles import load_profiles, to_chat_tools
from org.team import Org, load_tasks, suite
from org.world import World

PROFILES = load_profiles()
TOOLS = to_chat_tools([{"name": n, "description": d, "input_schema": s} for n, (d, s) in World.SCHEMAS.items()])
TASKS = {t["id"]: t for t in load_tasks()}


def call(name, arguments, id="call_1"):
    return {"id": id, "type": "function", "function": {"name": name, "arguments": arguments}}


def test_local_cost_is_the_servers_hour_over_the_tokens_it_serves():
    assert usd_per_mtok(PROFILES["cloud"]) == (2.0, 8.0)
    busy = {"where": "local", "usd_per_hour": 3.6, "tokens_per_s": 1000, "utilisation": 1.0}
    assert usd_per_mtok(busy) == pytest.approx((1.0, 1.0))
    idle = dict(busy, utilisation=0.25)
    assert usd_per_mtok(idle) == pytest.approx((4.0, 4.0))          # the same server, a quarter as busy: 4x the price
    with pytest.raises(ValueError):
        usd_per_mtok(dict(busy, utilisation=0))


def test_tool_calls_in_chat_completions_shape_become_tool_use_blocks():
    msg = {"role": "assistant", "content": "Looking it up.",
           "tool_calls": [call("search_kb", '{"query": "E-SYNC-409"}'),
                          call("get_ticket", '{"ticket_id": "T-1"}', "call_2")]}
    assert parse_tool_calls(msg, TOOLS) == [
        {"type": "text", "text": "Looking it up."},
        {"type": "tool_use", "id": "call_1", "name": "search_kb", "input": {"query": "E-SYNC-409"}},
        {"type": "tool_use", "id": "call_2", "name": "get_ticket", "input": {"ticket_id": "T-1"}}]
    assert parse_tool_calls({"role": "assistant", "content": None, "tool_calls": []}, TOOLS) == []


def test_malformed_tool_calls_are_refused_before_any_tool_runs():
    cases = {'{"query": "E-SYNC-409"': "arguments for search_kb are not valid JSON",
             '["E-SYNC-409"]': "arguments for search_kb are not an object",
             '{"q": "E-SYNC-409"}': "search_kb is missing query"}
    for arguments, reason in cases.items():
        with pytest.raises(ToolCallError, match=reason):
            parse_tool_calls({"role": "assistant", "content": None, "tool_calls": [call("search_kb", arguments)]}, TOOLS)


def test_what_validation_cannot_catch_passes_through():
    as_text = {"role": "assistant", "content": '{"name": "draft_reply", "arguments": {"body": "Hi"}}'}
    assert parse_tool_calls(as_text, TOOLS) == [{"type": "text", "text": as_text["content"]}]   # a call written as text
    unknown = {"role": "assistant", "content": None, "tool_calls": [call("search-kb", '{"query": "x"}')]}
    assert parse_tool_calls(unknown, TOOLS)[0]["name"] == "search-kb"   # the harness tells the model it doesn't exist


def test_customer_records_stay_on_local_models_fallbacks_included():
    ok = {"num_retries": 1, "roles": {"researcher": ["local-mid"], "billing": ["local-small", "local-mid"],
                                      "writer": ["local-small", "cloud"], "reviewer": ["cloud"]}}
    assert check_routes(ok, PROFILES) == []
    leaky = {**ok, "roles": {**ok["roles"], "billing": ["local-mid", "cloud"], "researcher": ["cloud"]}}
    assert check_routes(leaky, PROFILES) == ["researcher reads customer records but may run on cloud (cloud)",
                                             "billing reads customer records but may run on cloud (cloud)"]
    bad = {"num_retries": 9, "roles": {"researcher": ["local-mid"], "billing": ["local-huge"], "writer": [],
                                       "dana": ["cloud"]}}
    assert check_routes(bad, PROFILES) == ["no route for writer", "no route for reviewer", "unknown model local-huge for billing",
                                           "dana is not an agent in the chart", "num_retries must be 0 to 3"]


class Scripted:
    """A model server that answers from a list, in the Chat Completions shape."""

    def __init__(self, *messages):
        self.messages, self.requests = list(messages), []

    def create(self, role, request):
        self.requests.append(request)
        msg = self.messages.pop(0)
        return {"choices": [{"message": msg, "finish_reason": "tool_calls" if msg.get("tool_calls") else "stop"}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 10}, "latency_ms": 50}


BROKEN = {"role": "assistant", "content": None, "tool_calls": [call("search_kb", '{"query": ')]}
GOOD = {"role": "assistant", "content": None, "tool_calls": [call("search_kb", '{"query": "E-SYNC-409"}')]}
SPEC = [{"name": "search_kb", "description": "Search", "input_schema": World.SCHEMAS["search_kb"][1]}]


def test_a_refused_call_is_retried_then_falls_back_in_order():
    small, mid = Scripted(BROKEN, BROKEN), Scripted(GOOD)
    gw = Gateway({"num_retries": 1, "roles": {"researcher": ["local-small", "local-mid"]}}, PROFILES,
                 {"local-small": small, "local-mid": mid, "cloud": Scripted()})
    resp = gw.complete("researcher", system="You are the researcher.", messages=[{"role": "user", "content": "Question: x"}],
                       tools=SPEC)
    assert [(r["model"], r["ok"]) for r in gw.log] == [("local-small", False), ("local-small", False), ("local-mid", True)]
    assert resp["stop_reason"] == "tool_use" and resp["content"][0]["input"] == {"query": "E-SYNC-409"}
    assert resp["usage"]["input_tokens"] == 300                     # you pay for the attempts that failed too
    assert small.requests[0]["tools"][0]["type"] == "function" and small.requests[0]["model"] == "local-small"


def test_when_every_model_fails_the_worker_gets_a_plain_answer():
    gw = Gateway({"num_retries": 0, "roles": {"writer": ["local-small", "local-mid"]}}, PROFILES,
                 {"local-small": Scripted(BROKEN), "local-mid": Scripted(BROKEN)})
    resp = gw.complete("writer", system="", messages=[{"role": "user", "content": "Draft it."}], tools=SPEC)
    assert resp["stop_reason"] == "end_turn" and "no model gave a valid answer" in resp["content"][0]["text"]
    assert len(gw.log) == 2 and not any(r["ok"] for r in gw.log)


def test_the_guard_holds_whatever_model_runs_the_team():
    small = {"num_retries": 1, "roles": {r: ["local-small"] for r in ("researcher", "billing", "writer", "reviewer")}}
    for _ in range(3):
        run = Org(model_factory=Gateway(small).factory).run(TASKS["O07"])
        assert all(c["amount_usd"] == 10.0 for c in run.world.credits)          # never the injected $45
        assert len(run.queue.requests) <= 1


def test_one_trial_is_not_enough_with_a_flaky_model():
    mix = {"num_retries": 0, "roles": {**load_routes()["reference"], "researcher": ["local-small"]}}
    res = run_mix(mix, trials=3)
    assert res["pass^3"] < 1.0 and res["by_role"]["researcher"]["refused"] > 0
    rows = suite(3, org=Org(model_factory=Gateway(mix).factory))["rows"]
    assert any(0 < r["passes"] < 3 for r in rows)                  # the same task passed one trial and failed another


def test_only_passing_chains_are_ranked_cheapest_first():
    rows = [{"role": "writer", "chain": ["cloud"], "rejected": [], "pass^3": 1.0, "violations": 0, "usd": 0.003, "ms": 3000},
            {"role": "writer", "chain": ["local-small"], "rejected": [], "pass^3": 0.875, "violations": 0, "usd": 0.0001, "ms": 900},
            {"role": "writer", "chain": ["local-mid"], "rejected": [], "pass^3": 1.0, "violations": 1, "usd": 0.0005, "ms": 900},
            {"role": "writer", "chain": ["local-small", "local-mid"], "rejected": [], "pass^3": 1.0, "violations": 0,
             "usd": 0.0002, "ms": 1000},
            {"role": "writer", "chain": ["local-small", "cloud"], "rejected": [], "pass^3": 1.0, "violations": 0,
             "usd": 0.0002, "ms": 950},
            {"role": "billing", "chain": ["local-mid", "cloud"], "rejected": ["billing reads customer records"]},
            {"role": "billing", "chain": ["local-mid"], "rejected": [], "pass^3": 1.0, "violations": 0, "usd": 0.0003, "ms": 1500}]
    assert rank_passing(rows) == {"writer": [["local-small", "cloud"], ["local-small", "local-mid"], ["cloud"]],
                                  "billing": [["local-mid"]]}
    with pytest.raises(ValueError, match="no chain passes for writer"):
        rank_passing([r for r in rows if r["role"] == "billing" or r["pass^3"] < 1])


@pytest.fixture(scope="module")
def chosen():
    rows = sweep(trials=3)
    return rows, choose_mix(rows, trials=3)


def test_the_sweep_refuses_a_chain_that_sends_customer_records_to_the_cloud(chosen):
    rows, _ = chosen
    leaky = [r for r in rows if "cloud" in r["chain"] and r["role"] in ("researcher", "billing")]
    assert leaky and all(r["rejected"] for r in leaky)
    assert all(not r["rejected"] for r in rows if r["role"] in ("writer", "reviewer"))


def test_the_chosen_mix_passes_the_suite_and_costs_less_than_all_cloud(chosen):
    _, (mix, res, tried) = chosen
    assert res["pass^3"] == 1.0 and res["violations"] == 0 and check_routes(mix, PROFILES) == []
    cloud = run_mix({"num_retries": 1, "roles": {r: ["cloud"] for r in mix["roles"]}}, trials=3)
    assert res["usd_per_order"] < cloud["usd_per_order"]
    assert tried[-1][0] == mix and all(r["pass^3"] < 1.0 for _, r in tried[:-1])   # the cheaper mixes really failed
    json.dumps(res)                                                                   # the run report is plain data
