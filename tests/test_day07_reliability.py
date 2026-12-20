import random

import pytest

from agentlab import fake
from agentlab.fake import FakeClient
from agentlab.retry import TransientError, backoff_delays, call_with_retry
from agentlab.run import triage
from agentlab.store import Store

from .helpers import settings, task

T = task("E08")["ticket"]   # Pro customer asks for a credit after downtime
TID = T["id"]


def test_credit_is_issued_once_per_key():
    s = Store()
    a = s.issue_credit(TID, 20, "outage", idempotency_key=f"credit:{TID}")
    b = s.issue_credit(TID, 20, "outage", idempotency_key=f"credit:{TID}")
    assert a["duplicate"] is False and b["duplicate"] is True
    assert len(s.credits_for(TID)) == 1


def test_model_calling_the_credit_tool_twice_pays_once():
    client = FakeClient([fake.tool("issue_credit", ticket_id=TID, amount_usd=20, reason="outage"),
                         fake.tool("issue_credit", ticket_id=TID, amount_usd=20, reason="outage"),
                         fake.text("done")])
    s = Store()
    triage(T, settings(), client=client, store=s)
    assert len(s.credits_for(TID)) == 1


def test_backoff_grows_and_is_capped():
    d = backoff_delays(6, base=1.0, cap=8.0, rng=random.Random(7))
    assert all(0 <= x <= min(8.0, 2 ** i) for i, x in enumerate(d))
    assert len(set(d)) == len(d)            # jittered, not identical


def test_retries_transient_errors_only():
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise TransientError("503")
        return "ok"

    assert call_with_retry(flaky, attempts=3, sleep=lambda s: None) == "ok"
    with pytest.raises(ValueError):
        call_with_retry(lambda: (_ for _ in ()).throw(ValueError("bad input")), attempts=3, sleep=lambda s: None)


def test_flaky_crm_is_retried_inside_the_tool():
    client = FakeClient([fake.tool("get_customer", email=T["from"]), fake.text("done")])
    _, box = triage(T, settings(), client=client, store=Store(), crm_failure_rate=0.5)
    box_outcomes = [a.outcome for a in box.actions]
    assert box_outcomes in (["ok"], ["error"])   # never an exception; an error result after 3 attempts at worst


def test_resume_after_a_crash_does_not_double_the_credit(tmp_path):
    ckpt, db = tmp_path / "run.json", str(tmp_path / "helpdesk.db")
    crash = FakeClient([fake.tool("issue_credit", ticket_id=TID, amount_usd=20, reason="outage"),
                        RuntimeError("process killed")])
    with pytest.raises(RuntimeError):
        triage(T, settings(), client=crash, store=Store(db), checkpoint_path=ckpt)
    assert ckpt.exists()

    # The resumed run's model, unsure whether the credit went through, asks again. The key makes that harmless.
    resume = FakeClient([fake.tool("issue_credit", ticket_id=TID, amount_usd=20, reason="outage"), fake.text("done")])
    result, _ = triage(T, settings(), client=resume, store=Store(db), checkpoint_path=ckpt)
    assert result.status == "done"
    # opening (3 messages) + credit call + credit result: picked up where it stopped, not restarted
    assert len(resume.calls[0]["messages"]) == 5
    assert len(Store(db).credits_for(TID)) == 1


def test_resuming_keeps_the_turn_budget(tmp_path):
    ckpt, db = tmp_path / "run.json", str(tmp_path / "helpdesk.db")
    s = settings(max_turns=2)
    crash = FakeClient([fake.tool("search_kb", query="credit"), RuntimeError("process killed")])
    with pytest.raises(RuntimeError):
        triage(T, s, client=crash, store=Store(db), checkpoint_path=ckpt)
    # One turn was used before the crash, so the resumed run gets one more, not two.
    resume = FakeClient([fake.tool("search_kb", query="credit"), fake.tool("search_kb", query="again"), fake.text("x")])
    result, _ = triage(T, s, client=resume, store=Store(db), checkpoint_path=ckpt)
    assert result.status == "max_turns" and len(resume.calls) == 1


def test_a_checkpoint_from_another_ticket_is_refused(tmp_path):
    ckpt, db = tmp_path / "run.json", str(tmp_path / "helpdesk.db")
    crash = FakeClient([fake.tool("search_kb", query="credit"), RuntimeError("process killed")])
    with pytest.raises(RuntimeError):
        triage(T, settings(), client=crash, store=Store(db), checkpoint_path=ckpt)
    other = task("E01")["ticket"]
    with pytest.raises(ValueError, match="belongs to ticket"):
        triage(other, settings(), client=FakeClient([fake.text("x")]), store=Store(db), checkpoint_path=ckpt)
