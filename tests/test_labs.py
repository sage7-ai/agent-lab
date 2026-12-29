"""The lab tooling (labs/): every catalogue entry points at a real check and a valid starting branch, and every check
copes with a workspace where nothing has been done yet (it reports, it never crashes)."""
from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "labs"))
import checks  # noqa: E402

CATALOG = {k: v for k, v in json.loads((ROOT / "labs" / "catalog.json").read_text()).items() if not k.startswith("_")}
# The lab tooling is checked on main. A lab branch carries a stubbed starting point and only its own track, so these
# checks (which import the finished agent and every track's tests) would fail there for reasons that aren't the lab's.
pytestmark = pytest.mark.skipif(any((ROOT / m).exists() for m in ("LAB_DAY", "LAB_HARNESS", "LAB_SEC", "LAB_ORG")), reason="checked on main")


def test_catalog_entries_are_well_formed():
    for lab_id, lab in CATALOG.items():
        assert re.fullmatch(r"[a-z0-9-]+/\d{1,2}", lab_id), lab_id
        assert lab["check"] in checks.CHECKS, lab_id
        assert lab["start"] == "main" or re.fullmatch(r"(day|harness|sec|org)-\d\d", lab["start"]), lab_id
        assert lab["goal"].strip()


def test_every_check_reports_on_an_untouched_copy(tmp_path):
    work = tmp_path / "agent-lab"
    shutil.copytree(ROOT, work, ignore=shutil.ignore_patterns(".git", ".venv", "runs", "__pycache__", ".pytest_cache", ".lab", ".lab-out", "tests"))
    (work / "tests").mkdir()
    for name in checks.CHECKS:
        if name in ("tests", "capstone", "eid5", "harness", "sec", "sec1", "sec7", "org"):
            continue   # these run pytest; covered by the starting-point checks in MAINTAINING.md
        results = checks.run(name, work, None)
        assert results and all(isinstance(ok, bool) and msg for ok, msg in results), name
        assert not all(ok for ok, _ in results), f"{name} passed with no work done"


def test_policy_predictions_are_scored(tmp_path):
    work = tmp_path / "agent-lab"
    shutil.copytree(ROOT, work, ignore=shutil.ignore_patterns(".git", ".venv", "runs", "__pycache__", ".pytest_cache", ".lab", ".lab-out"))
    (work / "predictions.txt").write_text("allow\nallow\napprove\ndeny\ndeny\n")
    results = checks.check_lat2(work, None)
    assert results[0] == (True, "predictions.txt holds your five predictions (all five match the policy)")
    assert results[1][0] is False   # no working agreement yet


def test_junit_results_become_one_row_per_test(tmp_path):
    xml = tmp_path / "j.xml"
    xml.write_text('<testsuites><testsuite><testcase classname="tests.test_x" name="test_ok"/>'
                   '<testcase classname="tests.test_x" name="test_bad"><failure message="assert 1 == 2">tb</failure>'
                   '</testcase><testcase classname="tests.test_x" name="test_skip"><skipped/></testcase>'
                   '</testsuite></testsuites>')
    assert checks._junit(xml) == [{"name": "test_x::test_ok", "ok": True, "message": ""},
                                  {"name": "test_x::test_bad", "ok": False, "message": "assert 1 == 2"}]


def test_check_json_reports_checks_and_needs_a_lab(tmp_path, capsys, monkeypatch):
    import lab
    work = tmp_path / "agent-lab"
    shutil.copytree(ROOT, work, ignore=shutil.ignore_patterns(".git", ".venv", "runs", "__pycache__", ".pytest_cache", ".lab", ".lab-out"))
    assert lab.cmd_check_json(work) == 2
    out = json.loads(capsys.readouterr().out)
    assert out["passed"] is False and out["checks"] == [] and out["error"]
    (work / ".lab").write_text(json.dumps({"id": "leading-ai-teams/2", "start": None}))
    (work / "predictions.txt").write_text("allow\nallow\napprove\ndeny\ndeny\n")
    code = lab.cmd_check_json(work)
    out = json.loads(capsys.readouterr().out)
    assert out["lab"] == "leading-ai-teams/2" and out["label"].endswith("Day 2")
    assert out["checks"][0] == {"ok": True, "msg": "predictions.txt holds your five predictions (all five match the policy)", "todo": False}
    assert code == (0 if out["passed"] else 1) and out["tests"] == []


def test_run_without_an_entry_point_says_so(tmp_path, capsys):
    import lab
    work = tmp_path / "agent-lab"
    work.mkdir()
    (work / ".lab").write_text(json.dumps({"id": "leading-ai-teams/2", "start": None}))
    assert lab.cmd_run(work) == 3
    assert "no runnable entry point" in capsys.readouterr().out


GUIDE = json.loads((ROOT / "labs" / "catalog.json").read_text())


def test_every_lab_has_a_guide_of_the_right_shape():
    """The guide contract (sage7-site's lab workspace and Sage read it): steps with proofs and three hint tiers,
    explanations, the reference solution's files for code labs, an optional gpu flag."""
    explain = GUIDE.get("_explain", {})
    assert isinstance(explain, dict) and all(isinstance(v, str) and v.strip() for v in explain.values())
    for lab_id, lab in CATALOG.items():
        steps = lab.get("steps")
        assert isinstance(steps, list) and 1 <= len(steps) <= 12, lab_id
        ids = [s["id"] for s in steps]
        assert len(ids) == len(set(ids)), lab_id
        for s in steps:
            assert set(s) == {"id", "title", "do", "proof", "hints"}, (lab_id, s.get("id"))
            assert re.fullmatch(r"[a-z0-9][a-z0-9-]*", s["id"]) and 0 < len(s["title"]) <= 60, (lab_id, s["id"])
            assert s["proof"] and all(isinstance(p, str) and p.strip() for p in s["proof"]), (lab_id, s["id"])
            assert len(s["hints"]) == 3 and all(isinstance(h, str) and h.strip() for h in s["hints"]), (lab_id, s["id"])
            text = " ".join([s["title"], s["do"], *s["hints"]])
            assert "—" not in text and "–" not in text, (lab_id, s["id"])
        assert isinstance(lab.get("gpu", False), bool), lab_id
        sol = lab.get("solution")
        if sol is not None:
            assert lab["check"] in ("tests", "harness", "sec", "sec1", "sec7", "org") and sol.get("ref") == "main" and sol["paths"], lab_id
            assert all((ROOT / p).is_file() for p in sol["paths"]), lab_id
        for k, v in (lab.get("explain") or {}).items():
            assert isinstance(v, str) and v.strip(), (lab_id, k)


def test_every_test_a_code_lab_proves_is_explained_and_exists():
    names = {f"{p.stem}::{m}" for p in (ROOT / "tests").glob("test_*.py")
             for m in re.findall(r"^def (test_\w+)", p.read_text(), re.M)}
    for lab_id, lab in CATALOG.items():
        for s in lab["steps"]:
            for p in s["proof"]:
                if "::" in p:
                    hits = [n for n in names if re.fullmatch(p.replace("*", ".*"), n)]
                    assert hits, (lab_id, p)
                    assert all(h in GUIDE["_explain"] or f"{h.split('::')[0]}::*" in GUIDE["_explain"] for h in hits), (lab_id, p)
