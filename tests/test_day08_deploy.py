from dataclasses import replace

from agentlab import fake
from agentlab.fake import FakeClient
from agentlab.flags import bucket, choose_prompt_version, in_rollout
from agentlab.prompts import load_prompt
from agentlab.run import triage
from agentlab.store import Store

from .helpers import settings, task


def test_buckets_are_stable_and_spread():
    assert bucket("T-1", "v2") == bucket("T-1", "v2")
    keys = [f"T-{i}" for i in range(5000)]
    share = sum(in_rollout(k, 10, "v2") for k in keys) / len(keys)
    assert 0.08 < share < 0.12


def test_raising_the_percentage_only_adds_tickets():
    keys = [f"T-{i}" for i in range(2000)]
    at10 = {k for k in keys if in_rollout(k, 10, "v2")}
    at50 = {k for k in keys if in_rollout(k, 50, "v2")}
    assert at10 <= at50


def test_salt_makes_rollouts_independent():
    keys = [f"T-{i}" for i in range(2000)]
    a = {k for k in keys if in_rollout(k, 10, "v2")}
    b = {k for k in keys if in_rollout(k, 10, "v3")}
    assert a != b


def test_prompt_version_and_hash_are_recorded():
    p = load_prompt("v1")
    assert p.version == "v1" and len(p.sha) == 12
    assert p.sha == load_prompt("v1").sha


def test_rollout_choice():
    s = replace(settings(), candidate_prompt_version="v2", rollout_percent=100)
    assert choose_prompt_version("T-1", s) == "v2"
    s = replace(settings(), candidate_prompt_version="v2", rollout_percent=0)
    assert choose_prompt_version("T-1", s) == "v1"
    # At 30 percent about 30 percent of tickets get the candidate, and each ticket always gets the same one.
    s = replace(settings(), candidate_prompt_version="v2", rollout_percent=30)
    picks = [choose_prompt_version(f"T-{i}", s) for i in range(2000)]
    assert 0.25 < picks.count("v2") / len(picks) < 0.35
    assert picks == [choose_prompt_version(f"T-{i}", s) for i in range(2000)]


def test_shadow_run_changes_nothing(tmp_path, monkeypatch):
    import agentlab.prompts as prompts

    t = task("E07")["ticket"]
    (tmp_path / "v1.md").write_text(load_prompt("v1").text)
    (tmp_path / "v2.md").write_text(load_prompt("v1").text + "\nA candidate change.\n")
    monkeypatch.setattr(prompts, "PROMPTS", tmp_path)
    s = replace(settings(), shadow=True, candidate_prompt_version="v2", rollout_percent=0)
    script = [fake.tool("set_triage", ticket_id=t["id"], category="billing", priority="P2"), fake.text("live done"),
              fake.tool("escalate", ticket_id=t["id"], team="billing_ops", reason="dup"), fake.text("shadow done")]
    store = Store()
    triage(t, s, client=FakeClient(script), store=store, trace_path=tmp_path / "t.jsonl")
    escalations = store.db.execute("SELECT * FROM escalations").fetchall()
    assert escalations == []                              # the shadow's escalation was not applied
    assert '"shadow": true' in (tmp_path / "t.jsonl").read_text()
