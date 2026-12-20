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
    # >>> lab day=9
    runs: dict[str, dict] = defaultdict(lambda: {"cost": 0.0, "ms": 0.0, "escalated": False, "category": None})
    tool_calls = tool_errors = 0
    for s in spans:
        r = runs[s["run_id"]]
        r["ms"] += s.get("ms", 0)
        if s["span"] == "model":
            r["cost"] += s.get("cost_usd", 0)
        elif s["span"] == "tool":
            tool_calls += 1
            if s.get("outcome") in ("error", "denied"):
                tool_errors += 1
            if s.get("tool") == "escalate" and s.get("outcome") == "ok":
                r["escalated"] = True
            if s.get("tool") == "set_triage" and s.get("outcome") == "ok":
                r["category"] = (s.get("args") or {}).get("category")
    costs = [r["cost"] for r in runs.values()]
    times = [r["ms"] for r in runs.values()]
    return {
        "runs": len(runs),
        "cost_per_run_p50": percentile(costs, 50) if costs else None,
        "cost_per_run_p95": percentile(costs, 95) if costs else None,
        "cost_total": round(sum(costs), 4),
        "latency_per_run_p50_ms": percentile(times, 50) if times else None,
        "latency_per_run_p95_ms": percentile(times, 95) if times else None,
        "tool_error_rate": tool_errors / tool_calls if tool_calls else 0.0,
        "escalation_rate": sum(r["escalated"] for r in runs.values()) / len(runs) if runs else 0.0,
        "categories": dict(Counter(r["category"] for r in runs.values() if r["category"])),
    }
    # === stub
    # raise NotImplementedError("Day 9 lab: aggregate spans into per-run cost, latency and rates")
    # <<< lab


def psi(expected: dict[str, int], actual: dict[str, int], eps: float = 1e-4) -> float:
    """Population stability index between two category counts. 0 means identical mixes; it grows as they diverge."""
    # >>> lab day=9
    keys = set(expected) | set(actual)
    te, ta = sum(expected.values()) or 1, sum(actual.values()) or 1
    total = 0.0
    for k in keys:
        e = max(expected.get(k, 0) / te, eps)
        a = max(actual.get(k, 0) / ta, eps)
        total += (a - e) * math.log(a / e)
    return total
    # === stub
    # raise NotImplementedError("Day 9 lab: population stability index")
    # <<< lab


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
