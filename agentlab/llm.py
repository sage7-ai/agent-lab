"""The only module that talks to the model API.

Everything model-specific (request shape, betas, caching) is here, so swapping providers or models touches one file.
"""
from __future__ import annotations

from typing import Any

from .config import Settings

FALLBACK_BETA = "server-side-fallback-2026-07-01"
CONTEXT_EDITING_BETA = "context-management-2025-06-27"


def make_client():
    """Credentials come from the environment (ANTHROPIC_API_KEY or an `ant auth login` profile), never from code.

    The SDK already retries connection errors, 408, 409, 429 and 5xx with backoff (max_retries, default 2).
    Do not wrap model calls in a second retry loop; retries multiply.
    """
    import anthropic

    return anthropic.Anthropic(max_retries=2, timeout=120.0)


def build_request(settings: Settings, system_text: str, tools: list[dict], messages: list[dict]) -> dict[str, Any]:
    """Stable content first: tools, then system, then the growing messages. That order is what prompt caching needs."""
    params: dict[str, Any] = {
        "model": settings.model,
        "max_tokens": settings.max_tokens,
        # Explicit breakpoint at the end of the static prefix (tools + system render before it).
        "system": [{"type": "text", "text": system_text, "cache_control": {"type": "ephemeral"}}],
        "tools": tools,
        "messages": messages,
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": settings.effort},
        # Automatic caching for the growing conversation tail.
        "cache_control": {"type": "ephemeral"},
    }
    return params


def create(client, settings: Settings, params: dict[str, Any]):
    """Send one request. Uses the beta endpoint only when a beta feature is switched on."""
    betas: list[str] = []
    extra: dict[str, Any] = {}
    if settings.use_fallbacks:
        betas.append(FALLBACK_BETA)
        extra["fallbacks"] = "default"
    if settings.context_editing:
        betas.append(CONTEXT_EDITING_BETA)
        extra["context_management"] = {
            "edits": [{
                "type": "clear_tool_uses_20250919",
                "trigger": {"type": "input_tokens", "value": 30000},
                "keep": {"type": "tool_uses", "value": 3},
                "clear_at_least": {"type": "input_tokens", "value": 5000},
            }]
        }
    if betas:
        return client.beta.messages.create(betas=betas, **params, **extra)
    return client.messages.create(**params)


def block_to_dict(block: Any) -> dict:
    """Content blocks go back to the API unchanged (thinking blocks included). Never edit them."""
    if isinstance(block, dict):
        return block
    if hasattr(block, "to_dict"):
        return block.to_dict()
    return dict(vars(block))


def text_of(response) -> str:
    return "".join(b.text for b in response.content if getattr(b, "type", None) == "text")


COUNTERS = ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")


def _get(obj, key):
    return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)


def usage_of(response) -> dict[str, int]:
    """Top-level usage: the attempt that produced the returned message. Null counters become 0."""
    return {k: _get(response.usage, k) or 0 for k in COUNTERS}


def usage_lines(response, requested_model: str) -> list[tuple[str, dict[str, int]]]:
    """Every billed attempt as (model, usage).

    With server-side fallback, the top-level usage describes only the attempt that produced the message;
    usage.iterations lists every attempt, each billed at its own model's rate.
    """
    iterations = _get(response.usage, "iterations") or []
    if iterations:
        return [(_get(it, "model") or requested_model, {k: _get(it, k) or 0 for k in COUNTERS}) for it in iterations]
    return [(getattr(response, "model", None) or requested_model, usage_of(response))]
