"""Securing AI agents, Day 1: the threat model as code (agentlab/sec/threats.py)."""
from agentlab.sec import threats
from agentlab.tools import TOOLS

ALL = [t["name"] for t in TOOLS]


def test_every_tool_has_facts():
    """The threat model covers every tool the model can call: a tool nobody described is a tool nobody reviewed."""
    assert set(threats.FACTS) == set(ALL)


def test_each_tool_gets_its_legs():
    assert threats.legs("get_ticket") == {"untrusted"}
    assert threats.legs("search_kb") == {"untrusted"}                  # editable pages: retrieved text is untrusted
    assert threats.legs("get_customer") == {"untrusted", "private"}    # private, and holds fields the customer set
    assert threats.legs("draft_reply") == {"outward"}
    assert threats.legs("issue_credit") == {"outward"}


def test_an_unknown_tool_gets_all_three_legs():
    """Fail closed: a tool with no facts is assumed to do everything."""
    assert threats.legs("run_sql") == {"untrusted", "private", "outward"}


def test_the_triage_agent_breaks_the_rule_of_two():
    s = threats.session(ALL)
    assert s["legs"] == {"untrusted", "private", "outward"} and s["violates_rule_of_two"] is True


def test_a_session_without_private_data_keeps_the_rule():
    s = threats.session(["get_ticket", "search_kb", "set_triage", "draft_reply"])
    assert s["legs"] == {"untrusted", "outward"} and s["violates_rule_of_two"] is False


def test_every_injection_path_is_listed():
    p = threats.paths(ALL)
    assert ("get_ticket", "issue_credit") in p and ("get_customer", "draft_reply") in p and ("search_kb", "escalate") in p
    assert len(p) == 12                       # three untrusted sources x four outward sinks
    assert all(src != "set_triage" for src, _ in p)
    assert p == sorted(p)
