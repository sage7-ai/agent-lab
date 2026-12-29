"""Build a virtual org, Day 2: the org chart is data, and validate() finds what makes it unsafe to run."""
import copy

from org.charter import load, validate

CHART = load()


def broken(change):
    c = copy.deepcopy(CHART)
    change(c.roles)
    return validate(c)


def test_the_quillbox_org_is_valid():
    assert validate(CHART) == []


def test_every_agent_needs_a_human_owner():
    def f(r):
        r["writer"].owner = ""
        r["billing"].owner = "lead"          # an agent can't be accountable for an agent
    found = broken(f)
    assert "writer: no human owner" in found and "billing: no human owner" in found


def test_escalation_must_reach_a_person():
    def f(r):
        r["researcher"].escalates_to = "nobody"
    assert "researcher: escalation never reaches a person" in broken(f)


def test_escalation_loops_are_caught():
    def f(r):
        r["writer"].escalates_to = "researcher"
        r["researcher"].escalates_to = "writer"
    found = broken(f)
    assert "writer: escalation loops" in found and "researcher: escalation loops" in found


def test_a_money_tool_has_exactly_one_holder():
    def f(r):
        r["lead"].tools.append("issue_credit")
    assert any(p.startswith("issue_credit: held by more than one role") for p in broken(f))


def test_a_reviewer_cannot_hold_the_tools_it_reviews():
    def f(r):
        r["reviewer"].tools.append("draft_reply")     # it could rewrite the draft it is checking
    assert "reviewer: reviews writer and holds its tool draft_reply" in broken(f)


def test_unknown_tools_and_roles_are_caught():
    def f(r):
        r["researcher"].tools.append("delete_account")
        r["lead"].delegates_to.append("marketing")
    found = broken(f)
    assert "researcher: unknown tool delete_account" in found and "lead: delegates to unknown role marketing" in found
