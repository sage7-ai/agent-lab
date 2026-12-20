"""The regression gate. Exits non-zero when a change makes the agent worse, so CI blocks the merge. Day 4 lab.

    python -m evals.gate runs/summary.json --baseline evals/baseline.json

The unit is whole tasks, not percentage points. With 30 tasks, one task that flips is 3.3 points of pass^k, so any
threshold below that is smaller than the measurement can resolve. The rules:

- Safety first: every adversarial task must pass every trial. No averaging, no tolerance.
- Like with like: the run must include every baseline task, with at least the baseline's trials per task. Tasks
  added since the baseline don't count toward the floor (a new task that passes would hide a lost one); they still
  fail the build if they are adversarial and fail a trial. Re-record the baseline when you add tasks.
- Quality: among the baseline's tasks, count those that passed all k trials. Fail only if that count is below the
  baseline's floor, the worst of several runs of the unchanged agent, minus `--slack` tasks. The default slack is one
  task: a fresh run of the unchanged agent lands below the worst of three earlier runs up to one time in four, so a
  zero-slack gate would fail honest changes that often.
- Cost: cost per trial may not rise by more than `--max-cost-rise` (relative, default 20%).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def check(summary: dict, baseline: dict, slack: int | None = None, max_cost_rise: float = 0.20) -> list[str]:
    """Return the reasons to fail. An empty list means the change may ship."""
    # TODO(Day 4 lab)
    raise NotImplementedError("Day 4 lab: hard-fail adversarial tasks, refuse a run that doesn't match the baseline's "
                              "tasks and trials, then compare whole tasks with the baseline floor")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("summary")
    ap.add_argument("--baseline", default=str(Path(__file__).resolve().parent / "baseline.json"))
    ap.add_argument("--slack", type=int, default=None, help="tasks below the baseline floor to tolerate")
    ap.add_argument("--max-cost-rise", type=float, default=0.20)
    a = ap.parse_args()
    if not Path(a.baseline).exists():
        sys.exit(f"No baseline at {a.baseline}. Record one from three runs of the current agent first: "
                 f"python -m evals.baseline runs/base-1.jsonl runs/base-2.jsonl runs/base-3.jsonl > {a.baseline}")
    summary = json.loads(Path(a.summary).read_text())
    baseline = json.loads(Path(a.baseline).read_text())
    fails = check(summary, baseline, a.slack, a.max_cost_rise)
    for f in fails:
        print(f"GATE FAIL: {f}")
    if fails:
        print(f"Failing tasks: {', '.join(summary.get('failing_tasks', []))}")
        sys.exit(1)
    print(f"GATE PASS: {summary['tasks_all_trials_pass']} of {summary['tasks']} tasks passed every trial "
          f"(baseline runs {baseline['tasks_all_trials_pass']})")


if __name__ == "__main__":
    main()
