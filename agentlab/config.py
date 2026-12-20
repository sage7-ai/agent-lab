"""Every setting that changes behaviour lives here, so a trace can record exactly what ran.

Override any field with an environment variable: AGENTLAB_MODEL, AGENTLAB_EFFORT, AGENTLAB_PROMPT_VERSION, ...
"""
from __future__ import annotations

import os
from dataclasses import dataclass, fields, replace

CATEGORIES = ["billing", "account_access", "technical", "outage", "security", "feature_request", "privacy"]
PRIORITIES = ["P1", "P2", "P3", "P4"]
TEAMS = ["billing_ops", "engineering_oncall", "security", "account_mgmt"]


@dataclass(frozen=True)
class Settings:
    env: str = "dev"                      # dev | staging | prod
    model: str = "claude-opus-5-5"        # pinned model ID, never an alias you did not choose
    judge_model: str = "claude-sonnet-5-5"
    effort: str = "medium"                # low | medium | high | xhigh | max. Set explicitly: defaults differ by model.
    max_tokens: int = 16000
    max_turns: int = 12                   # hard stop for one run
    max_cost_usd: float = 0.50            # hard stop for one run
    prompt_version: str = "v1"
    auto_credit_limit_usd: float = 50.0   # policy: larger credits need a person
    use_fallbacks: bool = True            # server-side refusal fallbacks (beta), Day 7
    context_editing: bool = False         # server-side tool-result clearing (beta), Day 3
    rollout_percent: int = 0              # share of tickets on the candidate prompt, Day 8
    candidate_prompt_version: str = ""    # empty = no rollout
    shadow: bool = False                  # run the candidate without acting, Day 8
    tool_timeout_s: float = 10.0

    @classmethod
    def from_env(cls, **overrides) -> "Settings":
        s = cls()
        for f in fields(cls):
            raw = os.environ.get(f"AGENTLAB_{f.name.upper()}")
            if raw is None:
                continue
            if f.type in ("bool", bool):
                val = raw.lower() in ("1", "true", "yes")
            elif f.type in ("int", int):
                val = int(raw)
            elif f.type in ("float", float):
                val = float(raw)
            else:
                val = raw
            s = replace(s, **{f.name: val})
        return replace(s, **overrides)
