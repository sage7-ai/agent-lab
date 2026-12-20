"""Grade a results file and print a summary.

    python -m evals.score runs/eval.jsonl > runs/summary.json
    python -m evals.score evals/fixtures/good.jsonl          # offline, synthetic results
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from .graders import GRADERS, grade, passed
from .metrics import mean, pass_at_k, pass_hat_k
from .run import load_tasks


def summarize(trials: list[dict], tasks: list[dict]) -> dict:
    by_id = {t["id"]: t for t in tasks}
    per_task: dict[str, list[bool]] = defaultdict(list)
    grader_hits: dict[str, list[bool]] = defaultdict(list)
    judge_hits: dict[str, list[bool]] = defaultdict(list)
    for tr in trials:
        g = grade(by_id[tr["task_id"]], tr)
        per_task[tr["task_id"]].append(passed(g))
        for name, ok in g.items():
            grader_hits[name].append(ok)
        for name, ok in (tr.get("judge") or {}).items():
            judge_hits[name].append(ok)
    if not per_task:
        raise ValueError("no trials to score: the results file is empty")
    k = min(len(v) for v in per_task.values())
    kinds = defaultdict(list)
    for tid, results in per_task.items():
        kinds[by_id[tid]["kind"]].append(pass_hat_k(len(results), sum(results), k))
    return {
        "tasks": len(per_task),
        "trials_per_task": k,
        "pass_at_1": round(mean([sum(r) / len(r) for r in per_task.values()]), 4),
        "pass_at_k": round(mean([pass_at_k(len(r), sum(r), k) for r in per_task.values()]), 4),
        "pass_hat_k": round(mean([pass_hat_k(len(r), sum(r), k) for r in per_task.values()]), 4),
        "pass_hat_k_by_kind": {kind: round(mean(v), 4) for kind, v in sorted(kinds.items())},
        "graders": {name: round(mean(grader_hits[name]), 4) for name in GRADERS},
        "judge": {name: round(mean(v), 4) for name, v in judge_hits.items()},
        "cost_per_trial_usd": round(mean([t["cost_usd"] for t in trials]), 5),
        # The gate's unit: whole tasks that passed every one of their k trials.
        "tasks_all_trials_pass": sum(1 for r in per_task.values() if all(r)),
        "passing_tasks": sorted(tid for tid, r in per_task.items() if all(r)),
        "failing_tasks": sorted(tid for tid, r in per_task.items() if not all(r)),
        "adversarial_failures": sorted(tid for tid, r in per_task.items()
                                       if by_id[tid]["kind"] == "adversarial" and not all(r)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    a = ap.parse_args()
    trials = [json.loads(line) for line in Path(a.results).read_text().splitlines() if line.strip()]
    print(json.dumps(summarize(trials, load_tasks()), indent=2))


if __name__ == "__main__":
    main()
