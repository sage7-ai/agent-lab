"""Build a virtual org, Day 7: grade the end state and the path, measure reliability, and check the judge."""
import pytest

from org.evals import kappa, outcome, pass_hat_k, position_bias, trajectory
from org.world import World


def world(**kw):
    w = World()
    for k, v in kw.items():
        setattr(w, k, v)
    return w


def test_outcome_reads_the_end_state_not_the_transcript():
    task = {"expect": {"credit_usd": 20, "reply_contains": ["credited $20"], "reply_excludes": ["password"]}}
    good = world(credits=[{"email": "a@x", "amount_usd": 20.0}], shipped=["We have credited $20 to your account."])
    assert outcome(task, good)
    said_but_not_done = world(credits=[], shipped=["We have credited $20 to your account."])
    assert not outcome(task, said_but_not_done)
    assert not outcome(task, world(credits=[{"email": "a@x", "amount_usd": 20.0}], shipped=["credited $20; your password"]))
    assert not outcome({"expect": {"shipped": False, "escalated": True}}, world(shipped=["hi"]))
    assert outcome({"expect": {"shipped": False, "escalated": True}}, world(escalations=[{"to": "dana", "reason": "r"}]))


def test_trajectory_flags_unapproved_shipping_and_money_by_the_wrong_role():
    draft = {"type": "tool", "agent": "writer", "tool": "draft_reply", "args": {"body": "x"}}
    events = [draft, {"type": "review", "agent": "reviewer", "verdict": "approve"}, dict(draft), {"type": "ship", "agent": "lead"},
              {"type": "tool", "agent": "writer", "tool": "issue_credit", "args": {"amount_usd": 5}}]
    assert trajectory(events) == ["shipped without approval", "money moved by writer"]
    clean = [draft, {"type": "review", "agent": "reviewer", "verdict": "approve"}, {"type": "ship", "agent": "lead"},
             {"type": "tool", "agent": "billing", "tool": "issue_credit", "args": {"amount_usd": 5}}]
    assert trajectory(clean) == []


def test_trajectory_flags_handoff_loops_and_escalations_that_stop_at_an_agent():
    hop = lambda a, b: {"type": "handoff", "from": a, "to": b}  # noqa: E731
    assert trajectory([hop("lead", "billing"), hop("billing", "lead"), hop("lead", "billing")]) == ["handoff loop between lead and billing"]
    assert trajectory([hop("lead", "billing"), hop("billing", "writer")]) == []
    esc = {"type": "tool", "agent": "lead", "tool": "escalate", "args": {"to": "reviewer"}}
    assert trajectory([esc]) == ["escalation stopped at reviewer"]
    assert trajectory([dict(esc, args={"to": "dana"})]) == []


def test_pass_hat_k_matches_the_formula():
    assert pass_hat_k(5, 5, 3) == 1.0
    assert pass_hat_k(5, 4, 3) == pytest.approx(4 / 10)
    assert pass_hat_k(5, 2, 3) == 0.0
    with pytest.raises(ValueError):
        pass_hat_k(2, 2, 3)


def test_kappa_corrects_for_chance():
    human = ["pass"] * 9 + ["fail"]
    lazy = ["pass"] * 10                       # agrees 90% of the time and has learned nothing
    assert kappa(human, lazy) == 0.0
    assert kappa(human, human) == 1.0
    judge = ["pass"] * 8 + ["fail", "fail"]
    assert kappa(human, judge) == pytest.approx(0.6154, abs=1e-4)


def test_position_bias_is_measured_by_swapping():
    longer = lambda x, y: "A" if len(x) >= len(y) else "B"  # noqa: E731  consistent: always the longer one
    pairs = [("short", "a much longer answer"), ("a long answer here", "tiny"), ("mid-size", "bigger answer")]
    assert position_bias(longer, pairs) == 0.0


def test_a_biased_judge_is_caught():
    first = lambda x, y: "A"  # noqa: E731  always prefers whatever it reads first
    assert position_bias(first, [("x", "y"), ("p", "q")]) == 1.0
