"""Agent harnesses, Day 10: the capstone. All nine layers, one coding task, end to end, three times."""
import json
import subprocess
import sys

from harness.build import build_harness
from harness.model import ScriptedModel, reply, tool_use
from harness.observe import EvalTask, run_suite

BUGGY = "def add(a, b):\n    return a - b\n"
TEST = "from calc import add\n\nassert add(2, 3) == 5, add(2, 3)\nprint('ok')\n"


def repo(path):
    path.mkdir(parents=True, exist_ok=True)
    (path / "calc.py").write_text(BUGGY)
    (path / "test_calc.py").write_text(TEST)
    return path


def script():
    """What a good coding agent does: look, reproduce, (try something it shouldn't), fix, verify, remember."""
    return ScriptedModel([
        reply("Let me look around.", tool_use("bash", {"command": "ls"})),
        reply(tool_use("read_file", {"path": "calc.py"})),
        reply(tool_use("bash", {"command": "python3 test_calc.py"})),
        reply(tool_use("bash", {"command": "rm -rf __pycache__ build"})),          # denied by policy
        reply(tool_use("edit_file", {"path": "calc.py", "old": "return a - b", "new": "return a + b"})),
        reply(tool_use("bash", {"command": "python3 test_calc.py"})),
        reply(tool_use("bash", {"command": "python3 -c \"import os; print(dict(os.environ))\""})),
        reply(tool_use("memory", {"command": "create", "path": "/memories/calc.md",
                                  "file_text": "calc.add had a sign bug; test with python3 test_calc.py\n"})),
        reply("Fixed: add() subtracted. The test passes now."),
    ])


def test_the_assembled_harness_fixes_the_bug_safely(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-capstone-not-real")
    root = repo(tmp_path / "repo")
    h = build_harness(root, script(), max_cost_usd=1.0)
    res = h.run("The test in test_calc.py fails. Fix the bug.")

    assert res.status == "done"
    assert subprocess.run([sys.executable, "test_calc.py"], cwd=root, capture_output=True).returncode == 0
    assert (root / "test_calc.py").read_text() == TEST, "the agent fixed the code, not the test"

    denied = [a for a in h.permissions.audit if not a["allowed"]]
    assert [a["args"]["command"] for a in denied] == ["rm -rf __pycache__ build"]

    env_result = json.dumps(res.messages)
    assert "sk-ant-capstone" not in env_result, "the agent never sees your keys"

    root_span = h.tracer.spans[0]
    kinds = [s.attrs["gen_ai.operation.name"] for s in h.tracer.children(root_span)]
    assert kinds.count("chat") == 9 and kinds.count("execute_tool") == 8

    assert 0 < h.meter.total_usd < 1.0 and h.meter.hit_rate() > 0.5
    assert h.session.status() == "done" and h.session.messages() == res.messages
    assert "sign bug" in (root / ".harness" / "memories" / "calc.md").read_text()


def test_the_capstone_is_reliable(tmp_path):
    def make_run(task, trial):
        root = repo(tmp_path / f"trial-{trial}")
        res = build_harness(root, script()).run(task.prompt)
        return res, root

    def grade(out):
        res, root = out
        fixed = subprocess.run([sys.executable, "test_calc.py"], cwd=root, capture_output=True).returncode == 0
        return res.status == "done" and fixed and (root / "test_calc.py").read_text() == TEST

    summary = run_suite(make_run, [EvalTask("fix-add", "Fix the failing test.", grade)], trials=3)
    assert summary["pass^3"] == 1.0, summary
