"""Agent harnesses, Day 5: the execution environment. The harness's half of isolation."""
import time

import pytest

from harness.sandbox import Workspace
from harness.tools import Registry


def test_paths_cannot_leave_the_workspace(tmp_path):
    ws = Workspace(tmp_path / "ws")
    (tmp_path / "secret.txt").write_text("private")
    assert ws.resolve("src/app.py") == (tmp_path / "ws" / "src" / "app.py").resolve()
    for bad in ["../secret.txt", "../../etc/passwd", "/etc/passwd"]:
        with pytest.raises(ValueError):
            ws.resolve(bad)
    (tmp_path / "ws" / "link").symlink_to(tmp_path / "secret.txt")
    with pytest.raises(ValueError):
        ws.read("link")


def test_commands_never_see_secrets(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-not-real")
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_not_real")
    monkeypatch.setenv("MY_PASSWORD", "hunter2")
    out = Workspace(tmp_path).run("env")
    assert out["exit_code"] == 0
    assert "sk-ant-test" not in out["stdout"] and "ghp_not_real" not in out["stdout"] and "hunter2" not in out["stdout"]
    assert "PATH=" in out["stdout"]


def test_a_hung_command_times_out(tmp_path):
    out = Workspace(tmp_path, timeout_s=0.5).run("sleep 5")
    assert out["timed_out"] is True and out["exit_code"] is None


def test_a_timeout_kills_what_the_command_started(tmp_path):
    t0 = time.monotonic()
    out = Workspace(tmp_path, timeout_s=0.5).run("sleep 30 & sleep 30; echo never")
    assert out["timed_out"] is True and time.monotonic() - t0 < 5, "a child kept the pipes open"


def test_huge_output_is_capped_keeping_both_ends(tmp_path):
    out = Workspace(tmp_path, max_output_chars=1000).run("python3 -c \"print('A'*5000 + 'END')\"")
    assert out["truncated"] and len(out["stdout"]) < 1200
    assert out["stdout"].startswith("AAAA") and out["stdout"].rstrip().endswith("END")


def test_exit_codes_reach_the_model(tmp_path, monkeypatch):
    r = Registry()
    Workspace(tmp_path).register(r)
    out = r.call("bash", {"command": "exit 3"}, "t1")
    assert "[exit code 3]" in out["content"]
    # What reaches the model is the command's own output and exit code, never the harness's secrets.
    monkeypatch.setenv("HARNESS_TEST_TOKEN", "s3cret-value")
    out = r.call("bash", {"command": "echo token=$HARNESS_TEST_TOKEN; exit 4"}, "t2")
    assert "[exit code 4]" in out["content"] and "s3cret-value" not in out["content"]


def test_edit_refuses_ambiguous_matches(tmp_path):
    ws = Workspace(tmp_path / "ws")
    ws.write("a.py", "x = 1\nx = 1\n")
    with pytest.raises(ValueError):
        ws.edit("a.py", "x = 1", "x = 2")
    # ...and edits outside the workspace, even unambiguous ones.
    (tmp_path / "out.py").write_text("y = 1\n")
    with pytest.raises(ValueError):
        ws.edit("../out.py", "y = 1", "y = 2")
    assert (tmp_path / "out.py").read_text() == "y = 1\n"
