"""`lab moment`: on main (the full solution) every moment runs, never crashes, and the solution beats the naive draft
and the AI proposal. On a lab branch the stubs are unfinished, so this file skips itself there."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
ON_BRANCH = any((ROOT / m).exists() for m in ("LAB_DAY", "LAB_HARNESS", "LAB_SEC", "LAB_ORG"))
sys.path.insert(0, str(ROOT / "labs"))
import moments  # noqa: E402
import variants  # noqa: E402

# The answers the written days' moments read from the learner's files.
WRITTEN_REFERENCE = {"leading-ai-teams/2": {"predictions.txt": "allow\nallow\napprove\ndeny\ndeny\n"}}


@pytest.mark.skipif(ON_BRANCH, reason="moments compare against the full solution on main")
@pytest.mark.parametrize("lab", sorted(moments.MOMENTS))
def test_the_solution_beats_both_other_versions(lab, tmp_path):
    repo = ROOT
    if lab in WRITTEN_REFERENCE:   # a written day: give it the reference answer in a copy of the repository
        import shutil
        repo = tmp_path / "repo"
        shutil.copytree(ROOT, repo, ignore=shutil.ignore_patterns(".git", "__pycache__"))
        for name, text in WRITTEN_REFERENCE[lab].items():
            (repo / name).write_text(text)
    r = subprocess.run([sys.executable, str(repo / "labs" / "moments.py"), lab], cwd=repo, capture_output=True, text=True,
                       env={"PYTHONPATH": str(repo), "PATH": "/usr/bin:/bin", "LAB_REPO": str(repo)}, timeout=600)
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


def test_every_lab_pair_prints_a_proposal():
    import inspect
    for lab, (before, ai) in variants.VARIANTS.items():
        assert callable(ai) or isinstance(ai, type), lab
        assert len(inspect.getsource(ai)) > 80, lab
