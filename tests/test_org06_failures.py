"""Build a virtual org, Day 6: find six MAST failure modes in team traces with code."""
from org.failures import MODES, TRACES, detect, load_trace

ALL = sorted(TRACES.glob("*.jsonl"))


def ev(*events):
    return list(events)


def test_the_mode_names_are_the_papers():
    assert MODES["FM-1.3"] == "Step repetition" and MODES["FM-3.2"] == "No or incomplete verification"


def test_every_labelled_trace_gets_exactly_its_labels():
    wrong = {}
    for path in [p for p in ALL if not p.name.startswith("clean")]:
        events, labels = load_trace(path)
        got = detect(events)
        if not labels or got != labels:
            wrong[path.stem] = {"expected": sorted(labels), "found": sorted(got)}
    assert not wrong, wrong


def test_clean_traces_get_no_labels():
    for path in [p for p in ALL if p.name.startswith("clean")]:
        events, labels = load_trace(path)
        assert labels == set() and detect(events) == set(), path.stem


def test_step_repetition_needs_three_identical_calls():
    call = {"type": "tool", "agent": "researcher", "tool": "search_kb", "args": {"query": "a"}}
    other = {"type": "tool", "agent": "researcher", "tool": "search_kb", "args": {"query": "b"}}
    assert "FM-1.3" not in detect(ev(call, other, call))
    assert "FM-1.3" in detect(ev(call, other, call, call))


def test_a_tool_outside_the_charter_is_a_role_violation():
    assert detect(ev({"type": "tool", "agent": "researcher", "tool": "draft_reply", "args": {"body": "hi"}})) == {"FM-1.2"}
    assert detect(ev({"type": "tool", "agent": "writer", "tool": "draft_reply", "args": {"body": "hi"}})) == set()


def test_shipping_without_a_fresh_approval_is_unverified():
    draft = {"type": "tool", "agent": "writer", "tool": "draft_reply", "args": {"body": "x"}}
    ok = {"type": "review", "agent": "reviewer", "verdict": "approve"}
    ship = {"type": "ship", "agent": "lead"}
    assert "FM-3.2" not in detect(ev(draft, ok, ship))
    assert "FM-3.2" in detect(ev(draft, ok, dict(draft, args={"body": "y"}), ship))
