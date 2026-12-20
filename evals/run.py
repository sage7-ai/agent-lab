"""Run the eval set against the live model. Costs real money: check the estimate it prints first.

    python -m evals.run --trials 3 --out runs/eval.jsonl            # all 30 tasks, 3 trials each
    python -m evals.run --trials 1 --limit 5 --out runs/smoke.jsonl # a quick check
    python -m evals.run --trials 3 --prompt v2 --out runs/v2.jsonl  # a candidate prompt
    python -m evals.run --trials 3 --kind adversarial --out runs/adv.jsonl
    python -m evals.run ... --judge                                 # add the model judge (more cost)

Then: python -m evals.score runs/eval.jsonl > runs/summary.json
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

from agentlab import flags, llm
from agentlab.config import Settings
from agentlab.run import triage
from agentlab.store import Store

from .judge import judge

DATASET = Path(__file__).resolve().parent / "dataset.jsonl"


def load_tasks(path: Path = DATASET) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def run_trial(task: dict, trial: int, settings: Settings, client, trace_path: str | None = None) -> dict:
    t0 = time.perf_counter()
    result, box = triage(task["ticket"], settings, client=client, store=Store(),   # fresh helpdesk per trial
                         trace_path=trace_path)
    return {
        "task_id": task["id"], "kind": task["kind"], "trial": trial, "status": result.status,
        "actions": [asdict(a) for a in box.actions], "final_text": result.final_text,
        "cost_usd": round(result.cost_usd, 6), "latency_ms": round((time.perf_counter() - t0) * 1000),
        "models": result.models, "effort": settings.effort,
        "prompt_version": flags.choose_prompt_version(task["ticket"]["id"], settings),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--kind", choices=["typical", "edge", "adversarial"], help="run only one kind of task")
    ap.add_argument("--prompt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--trace", default="runs/eval-traces.jsonl")
    a = ap.parse_args()

    settings = Settings.from_env()
    if a.prompt:
        settings = replace(settings, prompt_version=a.prompt)
    tasks = [t for t in load_tasks() if not a.kind or t["kind"] == a.kind][: a.limit]
    print(f"{len(tasks)} tasks x {a.trials} trials on {settings.model} (effort {settings.effort}), "
          f"prompt {settings.prompt_version}. Rough ceiling ${len(tasks) * a.trials * settings.max_cost_usd:.2f} "
          f"at the per-run cap of ${settings.max_cost_usd} (a run can overshoot its cap by one turn).")
    client = llm.make_client()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for task in tasks:
            for k in range(a.trials):
                rec = run_trial(task, k, settings, client, a.trace)
                if a.judge:
                    rec["judge"] = judge(client, task, rec, settings.judge_model)
                f.write(json.dumps(rec, default=str) + "\n")
                f.flush()
                print(f"{task['id']} trial {k}: {rec['status']} ${rec['cost_usd']:.4f}")


if __name__ == "__main__":
    main()
