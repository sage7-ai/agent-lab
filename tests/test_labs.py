"""The lab tooling (labs/): every catalogue entry points at a real check and a valid starting branch, and every check
copes with a workspace where nothing has been done yet (it reports, it never crashes)."""
from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "labs"))
import checks  # noqa: E402

CATALOG = {k: v for k, v in json.loads((ROOT / "labs" / "catalog.json").read_text()).items() if not k.startswith("_")}


def test_catalog_entries_are_well_formed():
    for lab_id, lab in CATALOG.items():
        assert re.fullmatch(r"[a-z0-9-]+/\d{1,2}", lab_id), lab_id
        assert lab["check"] in checks.CHECKS, lab_id
        assert lab["start"] == "main" or re.fullmatch(r"(day|harness)-\d\d", lab["start"]), lab_id
        assert lab["goal"].strip()


def test_every_check_reports_on_an_untouched_copy(tmp_path):
    work = tmp_path / "agent-lab"
    shutil.copytree(ROOT, work, ignore=shutil.ignore_patterns(".git", ".venv", "runs", "__pycache__", ".pytest_cache", "tests"))
    (work / "tests").mkdir()
    for name in checks.CHECKS:
        if name in ("tests", "capstone", "eid5", "harness"):
            continue   # these run pytest; covered by the starting-point checks in MAINTAINING.md
        results = checks.run(name, work, None)
        assert results and all(isinstance(ok, bool) and msg for ok, msg in results), name
        assert not all(ok for ok, _ in results), f"{name} passed with no work done"


def test_policy_predictions_are_scored(tmp_path):
    work = tmp_path / "agent-lab"
    shutil.copytree(ROOT, work, ignore=shutil.ignore_patterns(".git", ".venv", "runs", "__pycache__", ".pytest_cache"))
    (work / "predictions.txt").write_text("allow\nallow\napprove\ndeny\ndeny\n")
    results = checks.check_lat2(work, None)
    assert results[0] == (True, "predictions recorded: all five match the policy")
    assert results[1][0] is False   # no working agreement yet
