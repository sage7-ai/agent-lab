"""Agent harnesses, Day 7: traces you can read, and evals that measure reliability."""
import json

import pytest

from harness.loop import Harness
from harness.model import ScriptedModel, reply, tool_use
from harness.observe import EvalTask, Tracer, pass_hat_k, run_suite
from harness.tools import Registry


def test_spans_nest_and_record_errors():
    t = Tracer()
    with t.span("invoke_agent") as root:
        with t.span("chat"):
            pass
        with pytest.raises(RuntimeError):
            with t.span("execute_tool bash"):
                raise RuntimeError("boom")
    assert [s.parent_id for s in t.spans] == [None, root.span_id, root.span_id]
    assert t.spans[2].status == "error" and t.spans[2].attrs["error.type"] == "RuntimeError"
    assert all(s.end is not None and s.end >= s.start for s in t.spans)


def test_a_run_produces_one_tree_with_genai_names(tmp_path):
    r = Registry()
    r.add("echo", "Echo.", {"properties": {"text": {"type": "string"}}, "required": ["text"]}, lambda text: text)
    t = Tracer()
    Harness(ScriptedModel([reply(tool_use("echo", {"text": "a"})), reply("done")]), r, tracer=t).run("go")
    root = t.spans[0]
    assert root.attrs["gen_ai.operation.name"] == "invoke_agent" and root.parent_id is None
    kinds = [s.attrs["gen_ai.operation.name"] for s in t.children(root)]
    assert kinds == ["chat", "execute_tool", "chat"]
    tool_span = t.children(root)[1]
    assert tool_span.attrs["gen_ai.tool.name"] == "echo" and tool_span.attrs["gen_ai.tool.call.id"]
    lines = [json.loads(x) for x in t.export(tmp_path / "trace.jsonl").read_text().splitlines()]
    assert len(lines) == 4 and lines[1]["attributes"]["gen_ai.usage.input_tokens"] >= 0


def test_pass_hat_k_needs_every_trial():
    assert pass_hat_k([True, True, True]) and not pass_hat_k([True, False, True]) and not pass_hat_k([])
    # In a suite, a task that fails one trial in three still counts for pass@1 but not for pass^3.
    flaky = EvalTask("flaky", "x", lambda outcome: outcome != 1)
    steady = EvalTask("steady", "x", lambda outcome: True)
    s = run_suite(lambda task, trial: trial, [flaky, steady], trials=3)
    assert s["per_task"]["flaky"] == [True, False, True] and s["pass^3"] == 0.5 and s["pass@1"] == round((2 / 3 + 1) / 2, 4)


def test_a_suite_reports_pass_at_1_and_pass_hat_k_and_survives_crashes():
    flaky = iter([True, False, True])

    def make_run(task, trial):
        if task.id == "crash":
            raise RuntimeError("environment failed to start")
        return {"ok": next(flaky) if task.id == "flaky" else True}

    tasks = [EvalTask("solid", "a", lambda out: out["ok"]), EvalTask("flaky", "b", lambda out: out["ok"]),
             EvalTask("crash", "c", lambda out: True)]
    s = run_suite(make_run, tasks, trials=3)
    assert s["per_task"] == {"solid": [True] * 3, "flaky": [True, False, True], "crash": [False] * 3}
    assert s["pass^3"] == round(1 / 3, 4)
    assert s["pass@1"] == round((1 + 2 / 3 + 0) / 3, 4)
    assert len(s["errors"]) == 3
