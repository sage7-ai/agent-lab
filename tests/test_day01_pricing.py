import pytest

from agentlab.pricing import cost_usd


def test_input_and_output_only():
    # 1M input at $4 + 1M output at $20
    assert cost_usd({"input_tokens": 1_000_000, "output_tokens": 1_000_000}, "claude-opus-5-5") == pytest.approx(24.0)


def test_cache_reads_and_writes_priced_separately():
    usage = {"input_tokens": 0, "output_tokens": 0,
             "cache_creation_input_tokens": 1_000_000, "cache_read_input_tokens": 1_000_000}
    # write: 1.25 x $2 input = $2.50; read: $0.10 (0.05x input on Sonnet 5.5)
    assert cost_usd(usage, "claude-sonnet-5-5") == pytest.approx(2.60)


def test_missing_counters_count_as_zero():
    assert cost_usd({"output_tokens": 2_000}, "claude-haiku-5-5") == pytest.approx(0.001)


def test_haiku_long_prompt_tier():
    # Over 100K prompt tokens, Haiku 5.5 input is $0.50 per million
    assert cost_usd({"input_tokens": 200_000}, "claude-haiku-5-5") == pytest.approx(0.10)


def test_unknown_model_is_an_error_not_zero():
    with pytest.raises(KeyError):
        cost_usd({"input_tokens": 10}, "some-other-model")
