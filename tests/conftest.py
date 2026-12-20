"""Tests are named test_dayNN_*.py. On a day-NN branch the LAB_DAY file holds NN, and tests for later days are skipped:
their code is still a stub. On main there is no LAB_DAY file and every test runs."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def pytest_addoption(parser):
    parser.addoption("--lab-days", default=None, help="only run tests for these days, e.g. 1-3")


def _day(item) -> int | None:
    m = re.match(r"test_day(\d+)_", Path(str(item.fspath)).name)
    return int(m.group(1)) if m else None


def pytest_collection_modifyitems(config, items):
    lab_day_file = ROOT / "LAB_DAY"
    current = int(lab_day_file.read_text().strip()) if lab_day_file.exists() else None
    window = config.getoption("--lab-days")
    lo, hi = (int(x) for x in window.split("-")) if window else (None, None)
    keep = []
    for item in items:
        d = _day(item)
        if window and (d is None or not lo <= d <= hi):
            continue
        if current is not None and d is not None and d > current:
            item.add_marker(pytest.mark.skip(reason=f"Day {d} lab: not started yet (LAB_DAY={current})"))
        keep.append(item)
    items[:] = keep
