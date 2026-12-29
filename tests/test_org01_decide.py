"""Build a virtual org, Day 1: measure what a team costs, then decide single, workflow or team with stated rules."""
from types import SimpleNamespace

from org.decide import TEAM_TOKEN_MULTIPLE, TaskProfile, choose, demo, token_multiple, tokens_by_agent


def R(**usage):
    return SimpleNamespace(usage=usage)


def P(**kw):
    base = dict(name="t", subtasks=3, predictable=False, coupled=False, context_tokens=50_000, value_usd=100.0,
                chat_cost_usd=0.05)
    return TaskProfile(**{**base, **kw})


def test_tokens_are_counted_per_agent_including_cache():
    runs = {"lead": [R(input_tokens=100, output_tokens=20, cache_read_input_tokens=300, cache_creation_input_tokens=50)],
            "worker": [R(input_tokens=10, output_tokens=5), R(input_tokens=40, output_tokens=5)]}
    assert tokens_by_agent(runs) == {"lead": 470, "worker": 60}


def test_the_multiple_is_team_total_over_single():
    assert token_multiple(200, {"lead": 300, "worker": 900}) == 6.0
    assert token_multiple(300, {"a": 100}) == 0.3


def test_coupled_work_stays_with_one_agent():
    c = choose(P(coupled=True, subtasks=6, value_usd=10_000))
    assert c.kind == "single" and any("decision" in r for r in c.reasons)


def test_one_piece_of_work_stays_with_one_agent():
    assert choose(P(subtasks=1)).kind == "single"


def test_predictable_subtasks_get_a_workflow():
    assert choose(P(predictable=True)).kind == "workflow"


def test_a_team_must_pay_for_its_tokens():
    cheap = P(value_usd=TEAM_TOKEN_MULTIPLE * 0.05 - 0.01)
    assert choose(cheap).kind == "single"


def test_broad_valuable_parallel_work_gets_a_team():
    c = choose(P(subtasks=4, context_tokens=600_000))
    assert c.kind == "team" and len(c.reasons) >= 2


def test_the_demo_team_costs_more_than_one_agent():
    out = demo()
    assert set(out["team"]) == {"researcher", "lead"}
    assert out["multiple"] == round(sum(out["team"].values()) / out["single"], 1) > 1
