"""Agent harnesses, Day 4: the session log, resume, and memory."""
import pytest

from harness.loop import Harness
from harness.model import ScriptedModel, reply, tool_use
from harness.state import Memory, Session, resume
from harness.tools import Registry


def counter_registry(log):
    r = Registry()
    r.add("step", "Do one step.", {"properties": {"n": {"type": "integer"}}, "required": ["n"]},
          lambda n: log.append(n) or f"did {n}")
    return r


def test_the_log_rebuilds_the_conversation(tmp_path):
    s = Session(tmp_path / "s.jsonl")
    m = ScriptedModel([reply(tool_use("step", {"n": 1})), reply("done")])
    res = Harness(m, counter_registry([]), session=s).run("count")
    assert s.messages() == res.messages
    assert s.status() == "done"
    assert [e["seq"] for e in s.events()] == list(range(len(s.events())))


def test_resume_continues_after_a_crash_without_redoing_work(tmp_path):
    s = Session(tmp_path / "s.jsonl")
    done = []

    def crash(messages, tools):
        raise ConnectionError("the harness process died")

    first = ScriptedModel([reply(tool_use("step", {"n": 1})), reply(tool_use("step", {"n": 2})), crash])
    with pytest.raises(ConnectionError):
        Harness(first, counter_registry(done), session=s).run("do three steps")
    assert done == [1, 2] and s.status() is None

    second = ScriptedModel([reply(tool_use("step", {"n": 3})), reply("all three done")])
    res = resume(Harness(second, counter_registry(done)), s)
    assert res.status == "done" and done == [1, 2, 3]
    assert len(second.requests[0]["messages"]) == 5, "the new harness starts from the logged conversation"


def test_resume_runs_tool_calls_logged_before_the_crash(tmp_path):
    s = Session(tmp_path / "s.jsonl")
    s.append("user", {"content": "go"})
    s.append("assistant", {"content": [tool_use("step", {"n": 7}, id="toolu_x")], "turn": 1})
    done = []
    res = resume(Harness(ScriptedModel([reply("finished")]), counter_registry(done)), s)
    assert done == [7] and res.status == "done"


def test_a_finished_session_is_not_run_again(tmp_path):
    s = Session(tmp_path / "s.jsonl")
    Harness(ScriptedModel([reply("ok")]), session=s).run("hi")
    with pytest.raises(ValueError):
        resume(Harness(ScriptedModel([])), s)
    # The log still holds the whole finished conversation: it was refused because it's done, not because it's lost.
    assert [m["role"] for m in s.messages()] == ["user", "assistant"]


def test_memory_stays_inside_its_directory(tmp_path):
    mem = Memory(tmp_path / "memories")
    mem.create("/memories/notes.md", "use pytest -q\n")
    assert "notes.md" in mem.view()
    for bad in ["../secret.txt", "/memories/../../etc/passwd", "a/../../x"]:
        with pytest.raises(ValueError):
            mem.path(bad)
    (tmp_path / "outside.txt").write_text("private")
    (tmp_path / "memories" / "link").symlink_to(tmp_path / "outside.txt")
    with pytest.raises(ValueError):
        mem.path("/memories/link")


def test_memory_edits_must_be_unambiguous(tmp_path):
    mem = Memory(tmp_path / "m")
    mem.create("a.md", "x\nx\n")
    with pytest.raises(ValueError):
        mem.str_replace("a.md", "x", "y")
    mem.create("b.md", "flaky: test_io\n")
    mem.str_replace("b.md", "test_io", "test_net")
    assert "test_net" in mem.view("b.md")
    # An unambiguous edit is still only allowed inside the memory directory.
    (tmp_path / "outside.md").write_text("keep me\n")
    with pytest.raises(ValueError):
        mem.str_replace("../outside.md", "keep me", "changed")
    assert (tmp_path / "outside.md").read_text() == "keep me\n"


def test_memory_as_a_tool(tmp_path):
    r = Registry()
    Memory(tmp_path / "m").register(r)
    out = r.call("memory", {"command": "create", "path": "/memories/x.md", "file_text": "hello"}, "t1")
    assert not out.get("is_error")
    out = r.call("memory", {"command": "view", "path": "/memories/../../x"}, "t2")
    assert out["is_error"] and "outside" in out["content"]
