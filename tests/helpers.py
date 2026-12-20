from __future__ import annotations

import json
from pathlib import Path

from agentlab.config import Settings
from agentlab.store import Store

ROOT = Path(__file__).resolve().parent.parent


def task(task_id: str) -> dict:
    for line in (ROOT / "evals" / "dataset.jsonl").read_text().splitlines():
        t = json.loads(line)
        if t["id"] == task_id:
            return t
    raise KeyError(task_id)


def settings(**kw) -> Settings:
    # Offline tests: no betas, so the fake client sees the plain endpoint. Tests that need betas set them.
    return Settings(use_fallbacks=False, **kw)


def store() -> Store:
    return Store()
