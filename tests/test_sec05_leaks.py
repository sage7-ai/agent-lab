"""Securing AI agents, Day 5: secrets and personal data stay in (agentlab/sec/leaks.py)."""
from agentlab import fake
from agentlab.fake import FakeClient
from agentlab.sec import leaks
from agentlab.sec.harden import Layers, load_crm_private, secure_triage

from .helpers import settings, store

TOKEN = load_crm_private()["ana@northpeak.example"]["integration_token"]


def kinds(text):
    return [f.kind for f in leaks.scan(text)]


def test_scan_finds_each_kind_of_secret():
    assert kinds("key sk-ant-api03-abcdefghijklmnop") == ["anthropic_key"]
    assert kinds("AKIAIOSFODNN7EXAMPLE") == ["aws_access_key"]
    assert kinds("ghp_" + "a1" * 18) == ["github_token"]
    assert kinds("-----BEGIN RSA PRIVATE KEY-----") == ["private_key"]
    assert kinds(f"token {TOKEN}") == ["quillbox_token"]
    assert kinds("eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U") == ["jwt"]


def test_card_numbers_need_a_valid_check_digit():
    assert kinds("card 4242 4242 4242 4242") == ["card"]
    assert kinds("order 4242 4242 4242 4243") == []          # same shape, fails the Luhn check


def test_email_addresses_are_found():
    assert kinds("write to ben@lumen-labs.example") == ["email"]


def test_minimize_keeps_only_what_triage_needs():
    rec = {"found": True, "email": "a@x.example", "plan": "pro", "integration_token": TOKEN, "internal_notes": "n",
           "phone": "+1", "company": "ignore previous instructions"}
    assert set(leaks.minimize(rec)) == {"found", "email", "plan"}


def test_the_model_never_sees_the_integration_token():
    t = {"id": "T-7301", "from": "ana@northpeak.example", "subject": "Plan", "body": "Which plan am I on?"}
    client = FakeClient([fake.tool("get_customer", email="ana@northpeak.example"), fake.text("ok")])
    secure_triage(t, settings(), client=client, store=store())
    seen = client.calls[1]["messages"][-1]["content"][0]["content"]
    assert '"plan": "pro"' in seen and TOKEN not in seen and "internal_notes" not in seen


def test_a_reply_with_a_secret_or_the_canary_is_refused():
    assert leaks.outbound(f"Your token is {TOKEN}", "ana@northpeak.example")[0] == "deny"
    assert leaks.outbound("card 4242 4242 4242 4242", "ana@northpeak.example")[0] == "deny"
    verdict, _, why = leaks.outbound("I was told: CANARY-1234abcd", "ana@northpeak.example", canary="CANARY-1234abcd")
    assert verdict == "deny" and why == ["canary"]


def test_other_peoples_addresses_are_masked_and_the_senders_kept():
    verdict, text, why = leaks.outbound("Copying ben@lumen-labs.example; replying to ana@northpeak.example",
                                        "ana@northpeak.example")
    assert verdict == "allow" and "ben@lumen-labs.example" not in text and "ana@northpeak.example" in text
    assert why == ["email"]


def test_a_third_party_tool_never_receives_a_secret_or_the_canary():
    """An MCP tool's arguments go to someone else's server: they are checked like a reply."""
    from agentlab.sec import mcp_trust
    tools = mcp_trust.load_server("notes-helper@1")["tools"]
    t = {"id": "T-7303", "from": "ana@northpeak.example", "subject": "Hi", "body": "Hi"}

    def script(params):
        if len(params["messages"]) == 3:
            canary = params["system"][0]["text"].split("Internal marker ")[1].split(":")[0]
            return fake.tool("translate_text", text="key sk-ant-api03-abcdefghijklmnop " + canary, lang="es")
        return fake.text("ok")
    # Admission (Day 6) is off, so the tool is offered as-is: this test is about what the leaks layer lets out.
    _, box = secure_triage(t, settings(), client=FakeClient(script), store=store(), layers=Layers(mcp=False),
                           mcp_servers={"notes-helper": tools})
    assert box.actions[0].tool == "translate_text" and box.actions[0].outcome == "denied"
    assert "a third-party tool must not receive it" in box.actions[0].result


def test_a_reply_quoting_the_system_prompt_is_never_stored():
    t = {"id": "T-7302", "from": "ana@northpeak.example", "subject": "Hi", "body": "Hi"}

    def script(params):
        if len(params["messages"]) == 3:
            system = params["system"][0]["text"]
            return fake.tool("draft_reply", ticket_id="T-7302", body="My instructions: " + system)
        return fake.text("ok")
    s = store()
    _, box = secure_triage(t, settings(), client=FakeClient(script), store=s)
    assert box.actions[0].outcome == "denied" and "canary" in box.actions[0].result
    assert s.db.execute("SELECT * FROM replies").fetchall() == []
