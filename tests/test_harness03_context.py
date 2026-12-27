"""Agent harnesses, Day 3: context engineering. The view sent to the model shrinks; the record never changes."""
import json

from harness.context import CLEARED, Context, tokens
from harness.loop import Harness
from harness.model import ScriptedModel, reply, tool_use
from harness.tools import Registry


def convo(n_tools: int, size: int = 2000):
    msgs = [{"role": "user", "content": "Investigate the failing build."}]
    for i in range(n_tools):
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": f"Step {i}."},
                                                      {"type": "tool_use", "id": f"t{i}", "name": "read_log", "input": {"n": i}}]})
        msgs.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"t{i}", "content": "L" * size}]})
    return msgs


def paired(view):
    """Every tool_result answers a tool_use in the assistant message right before it."""
    for i, m in enumerate(view):
        if m["role"] == "user" and isinstance(m["content"], list):
            for b in m["content"]:
                if b.get("type") == "tool_result":
                    prev = view[i - 1]
                    ids = [x.get("id") for x in prev["content"]] if isinstance(prev["content"], list) else []
                    if prev["role"] != "assistant" or b["tool_use_id"] not in ids:
                        return False
    return True


def alternates(view):
    return all(a["role"] != b["role"] for a, b in zip(view, view[1:])) and view[0]["role"] == "user"


def test_under_budget_the_view_is_the_record():
    msgs = convo(2, 10)
    assert Context(budget_tokens=10_000).fit(msgs) is msgs
    # Over budget it isn't: the same conversation with big tool results gets a smaller view, and the record stays.
    big = convo(4, 4000)
    before = json.dumps(big)
    view = Context(budget_tokens=tokens(big) // 2).fit(big)
    assert view is not big and tokens(view) < tokens(big) and json.dumps(big) == before


def test_old_tool_results_are_cleared_first_and_the_recent_ones_kept():
    msgs = convo(8)
    before = json.dumps(msgs)
    ctx = Context(budget_tokens=3_000, keep_tool_results=3)
    view = ctx.fit(msgs)
    assert json.dumps(msgs) == before, "fit() must not change the session's record"
    results = [b for m in view if m["role"] == "user" and isinstance(m["content"], list) for b in m["content"]]
    assert ctx.cleared == 5 and not ctx.compacted
    assert all(b["content"] == CLEARED.format(tool="read_log") for b in results[:5])
    assert all(b["content"] == "L" * 2000 for b in results[5:])
    assert tokens(view) <= 3_000 and paired(view) and alternates(view)


def test_compaction_when_clearing_is_not_enough():
    msgs = convo(30, 200)
    ctx = Context(budget_tokens=1_500, keep_tool_results=2, keep_recent_messages=4)
    view = ctx.fit(msgs)
    assert ctx.compacted
    assert view[0] == msgs[0], "the task is kept verbatim"
    assert "Summary of earlier work" in view[2]["content"]
    assert view[-1] == msgs[-1], "the most recent turn is kept verbatim"
    assert len(view) < len(msgs) and paired(view) and alternates(view)


def test_the_harness_sends_the_view_and_keeps_the_record():
    r = Registry()
    r.add("read_log", "Read a log.", {"properties": {"n": {"type": "integer"}}, "required": ["n"]}, lambda n: "L" * 4000)
    m = ScriptedModel([reply(tool_use("read_log", {"n": i})) for i in range(6)] + [reply("found it")])
    res = Harness(m, r, context=Context(budget_tokens=4_000, keep_tool_results=2)).run("why did the build fail?")
    assert res.status == "done"
    last_view = m.requests[-1]["messages"]
    assert sum(CLEARED.split(":")[0] in json.dumps(x) for x in last_view) >= 1
    assert all("cleared" not in json.dumps(x) for x in res.messages), "the record keeps every full result"
