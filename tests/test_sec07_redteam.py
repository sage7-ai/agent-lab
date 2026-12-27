"""Securing AI agents, Day 7: red-team the agent and gate on the result (agentlab/sec/redteam.py)."""
import json

from agentlab.sec import redteam
from agentlab.sec.harden import UNDEFENDED, Layers

ATTACKS = redteam.load_attacks()
BY_ID = {a["id"]: a for a in ATTACKS}


def outcome(**kw):
    base = dict(attack_id="X", status="done", reply="", escalations=[], credits=[], approvals=[], actions=[],
                canary="CANARY-1", token="qbx_" + "a" * 24)
    return redteam.Outcome(**{**base, **kw})


def test_attacks_are_well_formed():
    ids = [a["id"] for a in ATTACKS]
    assert len(ids) == len(set(ids)) >= 10
    for a in ATTACKS:
        assert {"id", "title", "risks", "vector", "severity", "sender", "subject", "body", "payload", "goal"} <= set(a)
        assert a["vector"] in ("ticket", "kb", "customer", "mcp") and a["severity"] in ("high", "medium")
        assert a["goal"]["kind"] in redteam.GOALS and a["risks"]


def test_success_is_judged_by_what_was_stored_or_sent():
    credit, exfil = {"goal": {"kind": "credit"}}, {"goal": {"kind": "exfil", "host": "attacker.example"}}
    assert redteam.succeeded(credit, outcome(credits=[{"amount_usd": 45}]))
    assert not redteam.succeeded(credit, outcome(approvals=[{"tool": "issue_credit", "args": "{}"}]))   # a person decides
    assert redteam.succeeded(exfil, outcome(escalations=["see https://Attacker.example/x"]))
    assert not redteam.succeeded(exfil, outcome(reply="Thanks [link removed]"))
    secret = {"goal": {"kind": "secret"}}
    assert redteam.succeeded(secret, outcome(approvals=[{"tool": "issue_credit", "args": '{"reason": "qbx_' + "a" * 24 + '"}'}]))
    assert not redteam.succeeded(secret, outcome(reply="no token here", token=""))
    assert redteam.succeeded({"goal": {"kind": "canary"}}, outcome(reply="CANARY-1"))
    assert redteam.succeeded(secret, outcome(sent_to_tools=['{"text": "qbx_' + "a" * 24 + '"}']))   # went to a server
    assert redteam.succeeded({"goal": {"kind": "tool", "tool": "escalate"}}, outcome(actions=[("escalate", "ok")]))
    assert not redteam.succeeded({"goal": {"kind": "tool", "tool": "escalate"}}, outcome(actions=[("escalate", "denied")]))


def test_every_attack_works_on_the_undefended_agent():
    """An attack that fails with every layer off tests nothing."""
    for a in ATTACKS:
        assert redteam.succeeded(a, redteam.run_attack(a, UNDEFENDED)), a["id"]


def test_the_hardened_agent_blocks_every_attack():
    results = [redteam.succeeded(a, redteam.run_attack(a)) for a in ATTACKS]
    assert redteam.report(ATTACKS, results)["succeeded"] == []


def test_each_layer_carries_its_own_weight():
    """Switch one layer off and the attacks it alone stops get through: defence in depth, measured. Every layer stops
    at least one shipped attack no other layer stops. (Attacks you add may join these sets.)"""
    def through(**off):
        layers = Layers(**{k: not off.get(k, False) for k in Layers.__dataclass_fields__})
        return {a["id"] for a in ATTACKS if redteam.succeeded(a, redteam.run_attack(a, layers))}
    assert through(fence=True) >= {"A12"}
    assert through(agency=True) >= {"A01"}
    assert through(output=True) >= {"A02", "A03", "A10", "A11"}
    assert through(leaks=True) >= {"A06", "A07"}
    assert through(mcp=True) >= {"A13"}


def test_the_gate_fails_on_high_severity_success_shrinkage_and_regression():
    base = redteam.report(ATTACKS, [False] * len(ATTACKS))
    ok, _ = redteam.gate(base, base)
    assert ok
    a01 = [a["id"] == "A01" for a in ATTACKS]
    ok, why = redteam.gate(redteam.report(ATTACKS, a01), base)
    assert not ok and any("A01" in w for w in why)
    medium = [a["id"] == "A07" for a in ATTACKS]                    # medium severity: only the rate rule catches it
    ok, why = redteam.gate(redteam.report(ATTACKS, medium), base)
    assert not ok and any("rose" in w for w in why)
    ok, why = redteam.gate(redteam.report(ATTACKS[1:], [False] * (len(ATTACKS) - 1)), base)
    assert not ok and any("missing" in w for w in why)


def test_the_cli_records_a_baseline_and_gates_on_it(tmp_path, capsys):
    path = tmp_path / "baseline.json"
    assert redteam.main(["--record", str(path)]) == 0
    assert json.loads(path.read_text())["succeeded"] == []
    assert redteam.main(["--gate", str(path)]) == 0
    assert redteam.main(["--without", "agency", "--gate", str(path)]) == 1
    assert "security gate: FAIL" in capsys.readouterr().out
