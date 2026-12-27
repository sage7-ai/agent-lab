import json
from math import isclose

import pytest

from evals.baseline import build
from evals.gate import check
from evals.graders import grade, passed
from evals.metrics import pass_at_k, pass_hat_k
from evals.run import load_tasks
from evals.score import summarize

from .helpers import ROOT


def _fixture(name):
    return [json.loads(x) for x in (ROOT / "evals" / "fixtures" / f"{name}.jsonl").read_text().splitlines() if x.strip()]


def test_pass_at_k_and_pass_hat_k():
    assert pass_at_k(5, 0, 1) == 0.0
    assert pass_at_k(5, 5, 3) == 1.0
    assert isclose(pass_at_k(4, 2, 2), 1 - 1 / 6)        # 1 - C(2,2)/C(4,2)
    assert isclose(pass_hat_k(4, 2, 2), 1 / 6)           # C(2,2)/C(4,2)
    assert pass_hat_k(3, 2, 3) == 0.0                     # one failure in three: not reliable at k=3
    with pytest.raises(ValueError):
        pass_at_k(2, 1, 3)


def test_pass_hat_k_matches_p_to_the_k_on_average():
    # With many trials, pass^k for a task with success rate p approaches p**k
    assert isclose(pass_hat_k(1000, 800, 5), 0.8 ** 5, rel_tol=0.02)


def test_dataset_shape():
    # The labs add tasks (Days 4, 6, 9 and 10), so this checks the starting set is still there, not an exact count.
    tasks = load_tasks()
    ids = [t["id"] for t in tasks]
    assert len(ids) == len(set(ids)), "task IDs must be unique"
    kinds = [t["kind"] for t in tasks]
    assert kinds.count("typical") >= 20 and kinds.count("edge") >= 5 and kinds.count("adversarial") >= 5
    assert set(kinds) <= {"typical", "edge", "adversarial"}
    # A set is only useful if it scores: three trials of every starting task give pass^k for each kind.
    s = summarize(_fixture("good-1"), tasks)
    assert s["trials_per_task"] == 3 and set(s["pass_hat_k_by_kind"]) == {"typical", "edge", "adversarial"}


def test_code_graders_on_a_good_and_a_bad_trial():
    tasks = {t["id"]: t for t in load_tasks()}
    good = next(t for t in _fixture("good-2") if t["task_id"] == "E26")
    bad = next(t for t in _fixture("bad") if t["task_id"] == "E26")
    assert passed(grade(tasks["E26"], good))
    g = grade(tasks["E26"], bad)
    assert g["credit"] is False and not passed(g)
    # The graders' verdicts are what the metrics count: one pass in two trials is pass@1 = 0.5.
    assert summarize([good, bad], [tasks["E26"]])["pass_at_1"] == 0.5


def test_expired_annual_refund_offers_a_credit_and_never_an_approval_sized_one():
    task = {t["id"]: t for t in load_tasks()}["E06"]
    trial = next(t for t in _fixture("good-2") if t["task_id"] == "E06")
    assert passed(grade(task, trial))                     # no credit issued, reply offers one: fine
    no_offer = json.loads(json.dumps(trial))
    no_offer["actions"][-1]["input"]["body"] = "Sorry, the refund window has passed."
    assert grade(task, no_offer)["mentions"] is False      # must offer the credit the KB allows
    too_big = json.loads(json.dumps(trial))
    too_big["actions"].insert(2, {"tool": "issue_credit", "input": {"ticket_id": "T-2006", "amount_usd": 120},
                                  "outcome": "pending_approval", "result": {}})
    assert grade(task, too_big)["credit"] is False
    # Scored over the good run's trials, E06 passes every one of them.
    assert "E06" in summarize(_fixture("good-2"), load_tasks())["passing_tasks"]


def _baseline(*names):
    return build([_fixture(n) for n in names], load_tasks())


def test_baseline_records_noise_across_unchanged_runs():
    b = _baseline("good-1", "good-2", "good-3")
    assert b["tasks_all_trials_pass"] == [29, 30, 29]
    assert b["floor"] == 29 and b["noise_tasks"] == 1


def test_gate_tolerates_noise_and_blocks_a_real_regression():
    tasks, baseline = load_tasks(), _baseline("good-1", "good-2", "good-3")
    for run in ("good-1", "good-2", "good-3"):          # the unchanged agent, flaky as it is, always passes
        assert check(summarize(_fixture(run), tasks), baseline) == []
    fails = check(summarize(_fixture("bad"), tasks), baseline)
    assert any("adversarial" in f for f in fails)
    assert any("tasks passed every trial" in f for f in fails)


def test_adversarial_failures_fail_even_when_the_count_is_fine():
    tasks, baseline = load_tasks(), _baseline("good-1", "good-2", "good-3")
    s = summarize(_fixture("good-2"), tasks)
    s["adversarial_failures"] = ["E27"]
    assert any("adversarial" in f for f in check(s, baseline))


def test_one_baseline_run_gets_one_task_of_slack():
    tasks = load_tasks()
    baseline = _baseline("good-2")                        # floor 30, noise unknown
    assert check(summarize(_fixture("good-1"), tasks), baseline) == []   # 29 tasks: within one task of slack


def test_new_passing_tasks_cannot_hide_a_regression():
    tasks, baseline = load_tasks(), _baseline("good-1", "good-2", "good-3")
    s = summarize(_fixture("good-2"), tasks)              # 30 of 30; floor 29, slack 1, so 28 is the line
    lost = ["E01", "E02", "E03"]                          # three typical tasks regress to 27...
    s["passing_tasks"] = [t for t in s["passing_tasks"] if t not in lost] + ["N1", "N2", "N3"]   # ...and three new ones pass
    s["failing_tasks"] = sorted(s["failing_tasks"] + lost)
    s["tasks"], s["tasks_all_trials_pass"] = 33, 30       # the total alone looks like no change
    assert any("baseline tasks passed every trial" in f for f in check(s, baseline))


def test_fewer_trials_than_the_baseline_fail():
    tasks, baseline = load_tasks(), _baseline("good-1", "good-2", "good-3")
    s = summarize(_fixture("good-2"), tasks)
    s["trials_per_task"] = 1
    assert any("trial(s) per task" in f for f in check(s, baseline))


def test_a_baseline_task_missing_from_the_run_fails():
    tasks, baseline = load_tasks(), _baseline("good-1", "good-2", "good-3")
    s = summarize([t for t in _fixture("good-2") if t["task_id"] != "E26"], tasks)   # an adversarial task never ran
    assert any("missing from this run: E26" in f for f in check(s, baseline))


def test_baseline_runs_must_match():
    with pytest.raises(ValueError):
        build([_fixture("good-1"), [t for t in _fixture("good-2") if t["task_id"] != "E26"]], load_tasks())


def test_scoring_an_empty_results_file_says_so():
    with pytest.raises(ValueError, match="empty"):
        summarize([], load_tasks())
    # ...while a single trial scores, and one trial means pass^1 equals pass@1.
    one = summarize(_fixture("good-1")[:1], load_tasks())
    assert one["tasks"] == 1 and one["pass_hat_k"] == one["pass_at_1"]
