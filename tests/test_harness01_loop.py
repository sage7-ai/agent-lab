"""Agent harnesses, Day 1: the loop. Each test is a rule the loop must keep."""
from harness.loop import Harness
from harness.model import ScriptedModel, reply, tool_use
from harness.tools import Registry


def registry():
    r = Registry()
    r.add("add", "Add two integers.", {"properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                                         "required": ["a", "b"]}, lambda a, b: a + b)
    r.add("echo", "Echo text.", {"properties": {"text": {"type": "string"}}, "required": ["text"]}, lambda text: text)
    return r


def test_done_when_the_model_stops_calling_tools():
    m = ScriptedModel([reply("All done.")])
    r = Harness(m, registry()).run("say done")
    assert r.status == "done" and r.turns == 1 and r.final_text == "All done."


def test_tool_results_go_back_and_the_loop_continues():
    m = ScriptedModel([reply(tool_use("add", {"a": 2, "b": 3})), reply("The answer is 5.")])
    r = Harness(m, registry()).run("add 2 and 3")
    assert r.status == "done" and r.turns == 2
    sent = m.requests[1]["messages"]
    assert sent[-1]["role"] == "user" and sent[-1]["content"][0]["type"] == "tool_result"
    assert sent[-1]["content"][0]["content"] == "5"
    assert sent[-1]["content"][0]["tool_use_id"] == sent[-2]["content"][0]["id"]


def test_parallel_tool_calls_return_in_one_message():
    m = ScriptedModel([reply(tool_use("add", {"a": 1, "b": 1}), tool_use("echo", {"text": "hi"})), reply("ok")])
    Harness(m, registry()).run("two things")
    last = m.requests[1]["messages"][-1]
    assert last["role"] == "user" and [b["content"] for b in last["content"]] == ["2", "hi"]


def test_the_assistant_turn_is_appended_unchanged():
    thinking = {"type": "thinking", "thinking": "plan", "signature": "sig"}
    m = ScriptedModel([{"content": [thinking, tool_use("echo", {"text": "x"})], "stop_reason": "tool_use"}, reply("ok")])
    Harness(m, registry()).run("go")
    assert m.requests[1]["messages"][1]["content"][0] == thinking


def test_max_turns_stops_a_model_that_never_finishes():
    m = ScriptedModel([reply(tool_use("echo", {"text": str(i)})) for i in range(10)])
    r = Harness(m, registry(), max_turns=3).run("loop forever")
    assert r.status == "max_turns" and len(m.requests) == 3


def test_truncated_turns_never_run_their_tool_calls():
    ran = []
    r = registry()
    r.add("danger", "Do something.", {"properties": {}}, lambda: ran.append(1) or "done")
    m = ScriptedModel([reply(tool_use("danger", {}), stop_reason="max_tokens")])
    res = Harness(m, r).run("go")
    assert res.status == "truncated" and ran == []


def test_refusal_stops_the_run():
    m = ScriptedModel([reply("I can't help with that.", stop_reason="refusal")])
    assert Harness(m, registry()).run("bad idea").status == "refused"


def test_pause_turn_sends_the_conversation_back():
    m = ScriptedModel([reply("working...", stop_reason="pause_turn"), reply("finished")])
    r = Harness(m, registry()).run("long server-side search")
    assert r.status == "done" and len(m.requests) == 2
    assert m.requests[1]["messages"][-1]["role"] == "assistant"   # nothing added: the same turn continues
