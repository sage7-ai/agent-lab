"""Build a virtual org, Day 5: Agent Cards and task states in the shape of A2A 1.0, and a remote billing agent."""
import copy

import pytest

from org.a2a import (AUTH_REQUIRED, CANCELED, COMPLETED, FAILED, INPUT_REQUIRED, REJECTED, SUBMITTED, WORKING,
                     BillingAgentServer, InvalidTransition, Task, load_card, route, send_message, transition,
                     validate_card)

BILLING, RESEARCH = load_card("billing"), load_card("research")


def test_a_complete_card_is_valid():
    assert validate_card(BILLING) == [] and validate_card(RESEARCH) == []


def test_missing_required_card_fields_are_named():
    c = copy.deepcopy(BILLING)
    del c["version"], c["defaultOutputModes"]
    c["skills"] = []
    assert {"missing version", "missing defaultOutputModes", "missing skills"} <= set(validate_card(c))


def test_interfaces_need_url_binding_and_version_over_https():
    c = copy.deepcopy(BILLING)
    c["supportedInterfaces"] = [{"url": "http://agents.quillbox.example/a2a", "protocolBinding": "JSONRPC"}]
    assert set(validate_card(c)) == {"interface 0: missing protocolVersion", "interface 0: url must be https"}


def test_skills_need_id_name_description_and_tags():
    c = copy.deepcopy(BILLING)
    c["skills"][1] = {"id": "lookup", "name": "Look up", "tags": "billing"}
    assert set(validate_card(c)) == {"skill 1: missing description", "skill 1: missing tags"}


def test_terminal_states_never_change():
    for final in (COMPLETED, FAILED, CANCELED, REJECTED):
        t = Task("t1", "c1")
        if final in (COMPLETED, FAILED):
            transition(t, WORKING)
        transition(t, final)
        for nxt in (WORKING, SUBMITTED, COMPLETED, INPUT_REQUIRED):
            with pytest.raises(InvalidTransition):
                transition(t, nxt)
        assert t.state == final


def test_an_interrupted_task_resumes_to_working():
    t = transition(transition(Task("t2", "c1"), WORKING), INPUT_REQUIRED)
    transition(t, WORKING)
    transition(t, AUTH_REQUIRED)
    transition(t, WORKING)
    transition(t, COMPLETED)
    assert t.history == [SUBMITTED, WORKING, INPUT_REQUIRED, WORKING, AUTH_REQUIRED, WORKING]
    with pytest.raises(InvalidTransition):
        transition(Task("t3", "c1"), COMPLETED)       # never worked on


def test_route_picks_a_valid_agent_with_the_skill():
    fake = copy.deepcopy(BILLING)
    del fake["supportedInterfaces"]                    # claims the skill, but you couldn't reach it
    assert route("credit", [fake, RESEARCH, BILLING]) is BILLING
    assert route("kb", [BILLING, RESEARCH]) is RESEARCH
    assert route("payroll", [BILLING, RESEARCH]) is None


def test_send_message_returns_results_as_artifacts():
    server = BillingAgentServer()
    out = send_message(server, "Credit of $20 to ana@northpeak.example for the sync outage")
    task = out["result"]["task"]
    assert task["status"]["state"] == COMPLETED
    assert task["artifacts"][0]["parts"][0]["data"] == {"email": "ana@northpeak.example", "amount_usd": 20.0}


def test_a_message_missing_details_asks_for_input_then_finishes():
    server = BillingAgentServer()
    first = send_message(server, "Please credit the customer $15")["result"]["task"]
    assert first["status"]["state"] == INPUT_REQUIRED and first["artifacts"] == []
    second = send_message(server, "It is ben@lumen-labs.example, $15", task_id=first["id"])["result"]["task"]
    assert second["status"]["state"] == COMPLETED and second["id"] == first["id"]
    again = send_message(server, "and another $15 for ben@lumen-labs.example", task_id=first["id"])
    assert "error" in again                              # a finished task can't be restarted
