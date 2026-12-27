"""Agent harnesses, Day 9: what a run costs, and why the cache hit rate is the number to watch."""
import pytest

from harness.cost import Meter, Pricing, Router, percentile
from harness.loop import Harness
from harness.model import ScriptedModel, reply, tool_use
from harness.tools import Registry


def test_cache_reads_and_writes_are_priced():
    p = Pricing()
    usage = {"input_tokens": 1_000, "output_tokens": 500, "cache_creation_input_tokens": 10_000,
             "cache_read_input_tokens": 100_000}
    # Opus 5.5: $4 in, $20 out, $5 5-minute write, $0.20 read, per million tokens
    expected = (1_000 * 4 + 500 * 20 + 10_000 * 5 + 100_000 * 0.20) / 1_000_000
    assert p.cost("claude-opus-5-5", usage) == pytest.approx(expected)


def test_unknown_models_are_an_error_not_a_guess():
    with pytest.raises(KeyError):
        Pricing().cost("gpt-unknown", {"input_tokens": 1})
    # A known model is priced on every counter it bills, cache reads included.
    assert Pricing().cost("claude-haiku-5-5", {"cache_read_input_tokens": 1_000_000}) > 0


def run(caching):
    r = Registry()
    r.add("look", "Look.", {"properties": {"n": {"type": "integer"}}, "required": ["n"]}, lambda n: "result " * 200)
    m = ScriptedModel([reply(tool_use("look", {"n": i})) for i in range(8)] + [reply("done")], caching=caching)
    meter = Meter()
    Harness(m, r, system="You are a careful agent. " * 50, meter=meter).run("investigate")
    return meter


def test_a_stable_prefix_is_mostly_cache_reads_and_much_cheaper():
    cached, uncached = run(True), run(False)
    assert cached.hit_rate() > 0.6
    assert uncached.hit_rate() == 0
    assert cached.total_usd < uncached.total_usd * 0.7


def test_a_harness_stops_at_its_cost_budget():
    r = Registry()
    r.add("look", "Look.", {"properties": {}}, lambda: "x" * 4000)
    m = ScriptedModel([reply(tool_use("look", {})) for _ in range(50)])
    res = Harness(m, r, meter=Meter(), max_cost_usd=0.02).run("look forever")
    assert res.status == "budget_exceeded" and len(m.requests) < 50


def test_routing_and_percentiles():
    assert Router().pick("classify") == "claude-haiku-5-5" and Router().pick("plan") == "claude-opus-5-5"
    # Routing is worth it only on the real bill: a mostly cached classify call costs far less on the routed model.
    u = {"input_tokens": 2_000, "cache_read_input_tokens": 40_000, "cache_creation_input_tokens": 4_000, "output_tokens": 50}
    cheap, dear = Pricing().cost(Router().pick("classify"), u), Pricing().cost(Router().pick("plan"), u)
    assert 0 < cheap < dear / 5
    # ...and that bill counts the cached tokens too: reads are cheap, not free.
    assert cheap > Pricing().cost(Router().pick("classify"), {"input_tokens": 2_000, "output_tokens": 50})
    lat = [120, 80, 95, 300, 110, 90, 100, 105, 2000, 98]
    assert percentile(lat, 50) == 100 and percentile(lat, 95) == 2000
