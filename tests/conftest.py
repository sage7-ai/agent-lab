"""Two lab tracks share this repository.

- Build production agents: tests named test_dayNN_*.py. On a day-NN branch the LAB_DAY file holds NN, and tests for
  later days are skipped: their code is still a stub.
- Agent harnesses: tests named test_harnessNN_*.py. On a harness-NN branch the LAB_HARNESS file holds NN, the same way.

On main there is neither file and every test runs."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
TRACKS = {"day": "LAB_DAY", "harness": "LAB_HARNESS"}


def pytest_addoption(parser):
    parser.addoption("--lab-days", default=None, help="only run Build production agents tests for these days, e.g. 1-3")
    parser.addoption("--harness-days", default=None, help="only run Agent harnesses tests for these days, e.g. 1-3")


def _track_day(item) -> tuple[str | None, int | None]:
    m = re.match(r"test_(day|harness)(\d+)_", Path(str(item.fspath)).name)
    return (m.group(1), int(m.group(2))) if m else (None, None)


def _window(config, opt):
    w = config.getoption(opt)
    return tuple(int(x) for x in w.split("-")) if w else None


def pytest_collection_modifyitems(config, items):
    current = {t: int((ROOT / f).read_text().strip()) for t, f in TRACKS.items() if (ROOT / f).exists()}
    windows = {"day": _window(config, "--lab-days"), "harness": _window(config, "--harness-days")}
    any_window = any(windows.values())
    keep = []
    for item in items:
        track, d = _track_day(item)
        if any_window:
            w = windows.get(track) if track else None
            if w is None or not w[0] <= d <= w[1]:
                continue
        if track in current and d > current[track]:
            item.add_marker(pytest.mark.skip(reason=f"Day {d} lab: not started yet ({TRACKS[track]}={current[track]})"))
        keep.append(item)
    items[:] = keep
