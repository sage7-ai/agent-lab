"""One JSON line per step, so any run can be replayed, priced and debugged. Day 9 builds reports on top of this.

Attribute names follow the OpenTelemetry GenAI semantic conventions where one exists (gen_ai.*), so the same data can
move to an OpenTelemetry backend later without renaming. Those conventions are still marked Development.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from .policy import redact


class Tracer:
    def __init__(self, path: str | Path | None, run_id: str, base: dict[str, Any] | None = None):
        self.path = Path(path) if path else None
        self.run_id = run_id
        self.base = base or {}
        self.spans: list[dict] = []

    def span(self, name: str, ms: float, **attrs: Any) -> dict:
        rec = {"ts": time.time(), "run_id": self.run_id, "span": name, "ms": round(ms, 1), **self.base, **attrs}
        rec = _scrub(json.loads(json.dumps(rec, default=str)))
        self.spans.append(rec)
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
        return rec


def _scrub(x: Any) -> Any:
    """Redact every string value before it is written."""
    if isinstance(x, str):
        return redact(x)
    if isinstance(x, dict):
        return {k: _scrub(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_scrub(v) for v in x]
    return x


def read_spans(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
