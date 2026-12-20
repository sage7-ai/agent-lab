"""Dashboards from traces, and a drift alarm. Day 9 lab.

    python -m agentlab.report runs/traces.jsonl                     # the numbers
    python -m agentlab.report runs/traces.jsonl --baseline runs/last_week.jsonl   # plus drift
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict

from .latency import percentile
from .trace import read_spans


def summarize(spans: list[dict]) -> dict:
    """Per-run cost and latency, tool error rate, escalation rate, and the category mix."""
    # TODO(Day 9 lab)
    raise NotImplementedError("Day 9 lab: aggregate spans into per-run cost, latency and rates")


def psi(expected: dict[str, int], actual: dict[str, int], eps: float = 1e-4) -> float:
    """Population stability index between two category counts. 0 means identical mixes; it grows as they diverge."""
    # TODO(Day 9 lab)
    raise NotImplementedError("Day 9 lab: population stability index")


def alerts(current: dict, baseline: dict | None, psi_threshold: float = 0.2, max_cost_p95: float = 0.25,
           max_tool_error_rate: float = 0.05) -> list[str]:
    """Thresholds are starting points. Set yours from a few weeks of your own history."""
    out = []
    if current["cost_per_run_p95"] is not None and current["cost_per_run_p95"] > max_cost_p95:
        out.append(f"cost p95 ${current['cost_per_run_p95']:.3f} above ${max_cost_p95}")
    if current["tool_error_rate"] > max_tool_error_rate:
        out.append(f"tool error rate {current['tool_error_rate']:.1%} above {max_tool_error_rate:.0%}")
    if baseline:
        d = psi(baseline["categories"], current["categories"])
        if d > psi_threshold:
            out.append(f"category mix drifted: PSI {d:.2f} above {psi_threshold}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("traces")
    ap.add_argument("--baseline")
    a = ap.parse_args()
    cur = summarize(read_spans(a.traces))
    base = summarize(read_spans(a.baseline)) if a.baseline else None
    print(json.dumps({"current": cur, "alerts": alerts(cur, base)}, indent=2))


if __name__ == "__main__":
    main()
