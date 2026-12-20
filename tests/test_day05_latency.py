import pytest

from agentlab.latency import percentile, summarize


def test_nearest_rank_percentile():
    xs = [15, 20, 35, 40, 50]
    assert percentile(xs, 50) == 35
    assert percentile(xs, 100) == 50
    assert percentile(xs, 1) == 15
    assert percentile(list(range(1, 101)), 95) == 95


def test_percentile_needs_values():
    with pytest.raises(ValueError):
        percentile([], 50)


def test_summary_reports_tail_not_mean():
    samples = [{"ttft_ms": 400, "total_ms": 2000, "output_tokens": 100}] * 19 + \
              [{"ttft_ms": 9000, "total_ms": 30000, "output_tokens": 100}]
    s = summarize(samples)
    assert s["ttft_p50_ms"] == 400
    assert s["ttft_p95_ms"] == 400          # 1 slow request in 20 sits exactly at the 95th percentile boundary
    assert percentile([x["total_ms"] for x in samples], 100) == 30000
