"""Build a virtual org, Day 4: a shared ledger with owners and versions, artifacts by reference, context per role."""
import pytest

from org.charter import load
from org.ledger import Conflict, Ledger, NotOwner, Progress

CHART = load()


def test_only_the_owning_role_writes_a_key():
    led = Ledger(CHART)
    assert led.write("findings/kb", "E-SYNC-409: merge the conflicted copy", "researcher") == 1
    with pytest.raises(NotOwner):
        led.write("findings/kb", "nothing to see", "writer", expected_version=1)
    with pytest.raises(NotOwner):
        led.write("payroll/x", "1", "lead")           # nobody owns it, so nobody writes it


def test_a_stale_write_is_a_conflict_not_a_silent_overwrite():
    led = Ledger(CHART)
    led.write("draft/reply", "v1", "writer")
    led.write("draft/reply", "v2", "writer", expected_version=1)
    with pytest.raises(Conflict):
        led.write("draft/reply", "v2 from a stale read", "writer", expected_version=1)
    assert led.read("draft/reply").value == "v2" and led.read("draft/reply").version == 2


def test_artifacts_are_passed_by_reference():
    led = Ledger(CHART)
    big = "line of a long export\n" * 500
    ref = led.put_artifact(big, "researcher")
    assert ref.startswith("artifact://") and len(ref) == len("artifact://") + 12
    assert led.get(ref) == big and led.put_artifact(big, "researcher") == ref
    led.write("findings/export", ref, "researcher")
    assert big not in led.context_for("writer", budget_tokens=10_000)


def test_each_role_sees_only_what_it_reads():
    led = Ledger(CHART)
    led.write("plan/order", "credit question from ana", "lead")
    led.write("findings/kb", "credits up to $50", "researcher")
    led.write("draft/reply", "Hi Ana", "writer")
    ctx = led.context_for("researcher")
    assert "plan/order" in ctx and "findings/kb" not in ctx and "draft/reply" not in ctx
    assert "draft/reply" in led.context_for("reviewer") and "plan/order" not in led.context_for("reviewer")


def test_context_fits_the_budget_newest_first():
    led = Ledger(CHART)
    for i in range(30):
        led.write(f"findings/f{i:02d}", f"fact number {i} " + "detail " * 10, "researcher")
    ctx = led.context_for("writer", budget_tokens=120)
    lines = ctx.splitlines()
    assert lines[0].startswith("findings/f29") and 1 <= len(lines) < 30
    from harness.model import estimate_tokens
    assert estimate_tokens(ctx) <= 120


def test_the_team_replans_after_more_than_two_stalls():
    p = Progress()
    p.record(True)
    p.record(False)
    p.record(True, repeated=True)
    assert not p.needs_replan()
    p.record(False)
    assert p.stalls == 3 and p.needs_replan()
    p.replanned()
    p.record(False)
    p.record(True)
    assert p.stalls == 0 and not p.needs_replan()
