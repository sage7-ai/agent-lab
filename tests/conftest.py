"""Four lab tracks share this repository.

- Build production agents: tests named test_dayNN_*.py. On a day-NN branch the LAB_DAY file holds NN, and tests for
  later days are skipped: their code is still a stub.
- Agent harnesses: tests named test_harnessNN_*.py. On a harness-NN branch the LAB_HARNESS file holds NN, the same way.
- Securing AI agents: tests named test_secNN_*.py. On a sec-NN branch the LAB_SEC file holds NN, the same way. The
  security layers (agentlab/sec/) sit on top of the finished triage agent, so on a day-NN or harness-NN branch, where
  parts of that agent may be stubs, every sec test is skipped.
- Build a virtual org: tests named test_orgNN_*.py. On an org-NN branch the LAB_ORG file holds NN, the same way. The
  virtual org (org/) runs on the finished harness/, so on a day-NN, harness-NN or sec-NN branch every org test is skipped.

On main there is no marker file and every test runs."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
TRACKS = {"day": "LAB_DAY", "harness": "LAB_HARNESS", "sec": "LAB_SEC", "org": "LAB_ORG"}
OPTIONS = {"day": "--lab-days", "harness": "--harness-days", "sec": "--sec-days", "org": "--org-days"}


def pytest_addoption(parser):
    parser.addoption("--lab-days", default=None, help="only run Build production agents tests for these days, e.g. 1-3")
    parser.addoption("--harness-days", default=None, help="only run Agent harnesses tests for these days, e.g. 1-3")
    parser.addoption("--sec-days", default=None, help="only run Securing AI agents tests for these days, e.g. 1-3")
    parser.addoption("--org-days", default=None, help="only run Build a virtual org tests for these days, e.g. 1-3")


def _track_day(item) -> tuple[str | None, int | None]:
    m = re.match(r"test_(day|harness|sec|org)(\d+)_", Path(str(item.fspath)).name)
    return (m.group(1), int(m.group(2))) if m else (None, None)


def _window(config, opt):
    w = config.getoption(opt)
    return tuple(int(x) for x in w.split("-")) if w else None


def pytest_collection_modifyitems(config, items):
    current = {t: int((ROOT / f).read_text().strip()) for t, f in TRACKS.items() if (ROOT / f).exists()}
    windows = {t: _window(config, opt) for t, opt in OPTIONS.items()}
    any_window = any(windows.values())
    other_track_branch = "day" in current or "harness" in current
    not_org_branch = bool({"day", "harness", "sec"} & set(current))
    keep = []
    for item in items:
        track, d = _track_day(item)
        if any_window:
            w = windows.get(track) if track else None
            if w is None or not w[0] <= d <= w[1]:
                continue
        if track in current and d > current[track]:
            item.add_marker(pytest.mark.skip(reason=f"Day {d} lab: not started yet ({TRACKS[track]}={current[track]})"))
        elif track == "sec" and other_track_branch:
            item.add_marker(pytest.mark.skip(reason="the security track builds on the finished agent; not on this branch"))
        elif track == "org" and not_org_branch:
            item.add_marker(pytest.mark.skip(reason="the virtual org builds on the finished harness; not on this branch"))
        keep.append(item)
    items[:] = keep
