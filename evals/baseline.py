"""Record a baseline from several runs of the same, unchanged agent. Day 4 lab.

    python -m evals.run --trials 3 --out runs/base-1.jsonl     # run the whole set three times
    python -m evals.run --trials 3 --out runs/base-2.jsonl
    python -m evals.run --trials 3 --out runs/base-3.jsonl
    python -m evals.baseline runs/base-1.jsonl runs/base-2.jsonl runs/base-3.jsonl > evals/baseline.json

Nothing changed between those runs, so the spread between them is pure noise. The gate uses the worst of them as its
floor, which is why one baseline run is not enough.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .metrics import mean
from .run import load_tasks
from .score import summarize


def build(runs: list[list[dict]], tasks: list[dict]) -> dict:
    summaries = [summarize(r, tasks) for r in runs]
    ids = [sorted(s["passing_tasks"] + s["failing_tasks"]) for s in summaries]
    if any(i != ids[0] for i in ids) or len({s["trials_per_task"] for s in summaries}) > 1:
        raise ValueError("baseline runs must cover the same tasks with the same number of trials")
    counts = [s["tasks_all_trials_pass"] for s in summaries]
    return {
        "runs": len(summaries),
        "tasks": summaries[0]["tasks"],
        "task_ids": ids[0],                       # the gate compares only these, so a new task can't hide a regression
        "trials_per_task": summaries[0]["trials_per_task"],
        "tasks_all_trials_pass": counts,          # one count per baseline run
        "floor": min(counts),                     # the worst run of the unchanged agent
        "noise_tasks": max(counts) - min(counts),  # how far the same agent moves on its own
        "pass_hat_k": round(mean([s["pass_hat_k"] for s in summaries]), 4),
        "cost_per_trial_usd": round(mean([s["cost_per_trial_usd"] for s in summaries]), 5),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+", help="results files from separate runs of the same agent")
    a = ap.parse_args()
    runs = [[json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()] for p in a.results]
    print(json.dumps(build(runs, load_tasks()), indent=2))


if __name__ == "__main__":
    main()
