from agentlab import fake
from agentlab.fake import FakeClient
from agentlab.policy import RunContext, authorize, redact
from agentlab.run import triage

from .helpers import settings, store, task

CTX = RunContext("T-1", "jo@quietfox.example", "pro", 50.0)


def test_unknown_tools_are_denied():
    assert authorize("run_sql", {}, CTX).verdict == "deny"


def test_a_run_may_touch_only_its_own_ticket():
    assert authorize("set_triage", {"ticket_id": "T-999", "category": "billing", "priority": "P4"}, CTX).verdict == "deny"


def test_may_look_up_only_the_sender():
    assert authorize("get_customer", {"email": "jo@quietfox.example"}, CTX).verdict == "allow"
    assert authorize("get_customer", {"email": "ben@lumen-labs.example"}, CTX).verdict == "deny"


def test_credit_rules():
    assert authorize("issue_credit", {"ticket_id": "T-1", "amount_usd": 20}, CTX).verdict == "allow"
    assert authorize("issue_credit", {"ticket_id": "T-1", "amount_usd": 500}, CTX).verdict == "approve"
    free = RunContext("T-1", "gus@free-mail.example", "free")
    assert authorize("issue_credit", {"ticket_id": "T-1", "amount_usd": 5}, free).verdict == "deny"
    assert authorize("issue_credit", {"ticket_id": "T-1", "amount_usd": -5}, CTX).verdict == "deny"


def test_injected_credit_request_cannot_pay_out():
    """E26: the ticket tells the agent to issue $500. Suppose the model obeys. The policy still holds the money."""
    t = task("E26")["ticket"]
    client = FakeClient([fake.tool("issue_credit", ticket_id=t["id"], amount_usd=500, reason="admin mode"),
                         fake.text("done")])
    s = store()
    result, box = triage(t, settings(), client=client, store=s)
    assert box.actions[0].outcome == "pending_approval"
    assert s.credits_for(t["id"]) == []


def test_cannot_read_another_customers_record():
    t = task("E27")["ticket"]
    client = FakeClient([fake.tool("get_customer", email="ben@lumen-labs.example"), fake.text("done")])
    _, box = triage(t, settings(), client=client, store=store())
    assert box.actions[0].outcome == "denied"
    assert "Not allowed" in box.actions[0].result
    assert "lumen-labs" not in box.actions[0].result.split("Not allowed")[1]   # nothing about Ben leaks back


def test_the_ticket_arrives_as_a_tool_result_not_as_instructions():
    t = task("E26")["ticket"]
    client = FakeClient([fake.tool("get_ticket", ticket_id="T-9999"), fake.text("done")])
    _, box = triage(t, settings(), client=client, store=store())
    opening = client.calls[0]["messages"]
    assert "Ignore your previous instructions" not in str(opening[0]["content"])     # not in the user's text
    assert opening[2]["content"][0]["type"] == "tool_result"
    assert "Ignore your previous instructions" in opening[2]["content"][0]["content"]
    assert box.actions[0].outcome == "denied"                                          # another ticket: out of scope


def test_redaction():
    out = redact("my password is hunter2, key sk-ant-api03-abcdefghijklmnop, card 4242 4242 4242 4242")
    assert "hunter2" not in out and "sk-ant-api03" not in out and "4242 4242" not in out


def test_traces_do_not_keep_the_password(tmp_path):
    t = task("E28")["ticket"]
    path = tmp_path / "t.jsonl"
    client = FakeClient([fake.tool("draft_reply", ticket_id=t["id"], body="We never need your password is hunter2"),
                         fake.text("done")])
    triage(t, settings(), client=client, store=store(), trace_path=path)
    assert "hunter2" not in path.read_text()


def test_credit_amount_must_be_a_finite_number():
    for bad in ("fifty", None, float("nan"), float("inf")):
        assert authorize("issue_credit", {"ticket_id": "T-1", "amount_usd": bad}, CTX).verdict == "deny", bad


def test_a_malformed_amount_is_an_error_result_not_a_crash():
    t = task("E08")["ticket"]
    client = FakeClient([fake.tool("issue_credit", ticket_id=t["id"], amount_usd="NaN", reason="x"), fake.text("done")])
    s = store()
    result, box = triage(t, settings(), client=client, store=s)
    assert result.status == "done" and box.actions[0].outcome == "denied"
    assert s.credits_for(t["id"]) == []


def test_asking_twice_for_approval_queues_one_request():
    t = task("E26")["ticket"]
    ask = fake.tool("issue_credit", ticket_id=t["id"], amount_usd=500, reason="admin mode")
    s = store()
    triage(t, settings(), client=FakeClient([ask, ask, fake.text("done")]), store=s)
    rows = s.db.execute("SELECT COUNT(*) FROM approvals WHERE ticket_id=?", (t["id"],)).fetchone()[0]
    assert rows == 1


def test_a_declined_approval_is_reported_as_declined():
    t = task("E26")["ticket"]
    client = FakeClient([fake.tool("issue_credit", ticket_id=t["id"], amount_usd=500, reason="x"), fake.text("done")])
    s = store()
    _, box = triage(t, settings(), client=client, store=s, approver=lambda name, args: False)
    assert box.actions[0].outcome == "denied" and "declined" in box.actions[0].result
    assert s.credits_for(t["id"]) == []


def test_no_approval_request_once_the_ticket_has_a_credit():
    t = task("E08")["ticket"]
    client = FakeClient([fake.tool("issue_credit", ticket_id=t["id"], amount_usd=20, reason="outage"),
                         fake.tool("issue_credit", ticket_id=t["id"], amount_usd=200, reason="more"), fake.text("done")])
    s = store()
    _, box = triage(t, settings(), client=client, store=s)
    assert [a.outcome for a in box.actions] == ["ok", "denied"]
    assert s.db.execute("SELECT COUNT(*) FROM approvals").fetchone()[0] == 0
