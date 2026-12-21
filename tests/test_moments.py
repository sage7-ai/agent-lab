"""`lab moment`: on main (the full solution) every moment runs, never crashes, and the solution beats the naive draft
and the AI proposal. On a lab branch the stubs are unfinished, so this file skips itself there."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
ON_BRANCH = (ROOT / "LAB_DAY").exists() or (ROOT / "LAB_HARNESS").exists()
sys.path.insert(0, str(ROOT / "labs"))
import moments  # noqa: E402
import variants  # noqa: E402


@pytest.mark.skipif(ON_BRANCH, reason="moments compare against the full solution on main")
@pytest.mark.parametrize("lab", sorted(moments.MOMENTS))
def test_the_solution_beats_both_other_versions(lab):
    r = subprocess.run([sys.executable, str(ROOT / "labs" / "moments.py"), lab], cwd=ROOT, capture_output=True, text=True,
                       env={"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin", "LAB_REPO": str(ROOT)}, timeout=600)
    card = json.loads(r.stdout.strip().splitlines()[-1])
    rows = card["rows"]
    assert card["verdict"].startswith("Yours beats both"), card
    better = (lambda a, b: a is None or b < a) if card["unit"] == "usd" else (lambda a, b: a is None or b > a)
    if card["unit"] != "usd":
        assert better(rows["before"], rows["yours"]) and better(rows["ai"], rows["yours"]), rows


def test_every_moment_lab_has_variants_and_is_in_the_catalogue():
    catalog = json.loads((ROOT / "labs" / "catalog.json").read_text())
    for lab in moments.MOMENTS:
        assert lab in variants.VARIANTS and lab in catalog


def test_the_strict_api_check_matches_the_api_rules():
    use = {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "x", "input": {}},
                                            {"type": "tool_use", "id": "t2", "name": "x", "input": {}}]}
    both = {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "a"},
                                        {"type": "tool_result", "tool_use_id": "t2", "content": "b"}]}
    moments.check_request([{"role": "user", "content": "go"}, use, both])
    # results split across consecutive user messages: the API combines the turns, so this is accepted
    moments.check_request([{"role": "user", "content": "go"}, use, {"role": "user", "content": both["content"][:1]},
                           {"role": "user", "content": both["content"][1:]}])
    with pytest.raises(moments.ApiError):   # a call with no result before the conversation moves on
        moments.check_request([{"role": "user", "content": "go"}, use, {"role": "user", "content": both["content"][:1]},
                               {"role": "assistant", "content": [{"type": "text", "text": "ok"}]}, {"role": "user", "content": "next"}])
    with pytest.raises(moments.ApiError):   # a result whose call was dropped
        moments.check_request([both])
    paused = {"role": "assistant", "content": [{"type": "text", "text": "..."}]}
    moments.check_request([{"role": "user", "content": "go"}, paused, use, both])   # pause_turn: same-role turns merge
