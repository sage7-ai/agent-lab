"""Day 5: what effort and model choice cost you, in dollars, seconds and correctness. Costs real money (a few cents
per configuration with the defaults below; the script prints the total).

    python scripts/day05_sweep.py                       # opus-5-5 at low, medium, high on 8 tickets
    python scripts/day05_sweep.py --models claude-opus-5-5 claude-sonnet-5-5 --efforts low medium

For each configuration it streams a single classification call per ticket, measures time to first text and total time,
checks the category against the eval set, and prices the call.

Caching check: this system prompt is short. Count it with messages.count_tokens; if it is under the model's minimum
cacheable length, usage.cache_read_input_tokens stays 0 however often you run it. The agent loop's prefix (tool
definitions plus system prompt) is longer: compare its traces.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import anthropic  # noqa: E402

from agentlab.config import CATEGORIES  # noqa: E402
from agentlab.latency import measure_stream, summarize  # noqa: E402
from agentlab.pricing import cost_usd  # noqa: E402
from evals.run import load_tasks  # noqa: E402

SYSTEM = (ROOT / "prompts" / "triage" / "v1.md").read_text() + "\n\nFor this request, do not use tools. Reply with only the category."


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["claude-opus-5-5"])
    ap.add_argument("--efforts", nargs="+", default=["low", "medium", "high"])
    ap.add_argument("--n", type=int, default=8)
    a = ap.parse_args()
    client = anthropic.Anthropic()
    tasks = load_tasks()[: a.n]
    grand = 0.0
    for model in a.models:
        for effort in a.efforts:
            samples, correct, cost = [], 0, 0.0
            for t in tasks:
                params = {
                    "model": model, "max_tokens": 4000, "output_config": {"effort": effort},
                    "system": [{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}],
                    "messages": [{"role": "user", "content": f"Categories: {', '.join(CATEGORIES)}.\n\n{t['ticket']['body']}"}],
                }
                m = measure_stream(client, params)
                samples.append(m)
                cost += cost_usd(m["usage"], m["model"])
                correct += int(m["text"].strip().strip(".").lower() in t["expect"]["category"])
            s = summarize(samples)
            grand += cost
            print(json.dumps({"model": model, "effort": effort, "accuracy": round(correct / len(tasks), 2),
                              "cost_usd": round(cost, 4), **s}))
    print(f"total spent: ${grand:.4f}")


if __name__ == "__main__":
    main()
