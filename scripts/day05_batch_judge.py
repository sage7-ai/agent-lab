"""Day 5: grade a results file with the model judge through the Message Batches API, at half the price of live calls.
Batches suit work nobody is waiting for: grading, backfills, nightly evals. Most finish within an hour; the limit is 24.

    python scripts/day05_batch_judge.py submit runs/eval.jsonl          # prints a batch ID
    python scripts/day05_batch_judge.py collect <batch_id> runs/eval.jsonl runs/eval_judged.jsonl
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import anthropic  # noqa: E402

from agentlab.config import Settings  # noqa: E402
from evals.judge import CRITERIA, judge_request  # noqa: E402
from evals.run import load_tasks  # noqa: E402


def _trials(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def submit(results: str) -> None:
    client, tasks = anthropic.Anthropic(), {t["id"]: t for t in load_tasks()}
    model = Settings.from_env().judge_model
    requests = [{"custom_id": f"{tr['task_id']}-{tr['trial']}", "params": judge_request(tasks[tr["task_id"]], tr, model)}
                for tr in _trials(results)]
    batch = client.messages.batches.create(requests=requests)
    print(batch.id, batch.processing_status)


def collect(batch_id: str, results: str, out: str) -> None:
    client = anthropic.Anthropic()
    batch = client.messages.batches.retrieve(batch_id)
    if batch.processing_status != "ended":
        sys.exit(f"batch is {batch.processing_status}; try again later")
    verdicts: dict[str, dict] = {}
    for r in client.messages.batches.results(batch_id):     # results arrive in any order: key by custom_id
        if r.result.type == "succeeded":
            text = next(b.text for b in r.result.message.content if b.type == "text")
            verdicts[r.custom_id] = {k: bool(v["pass"]) for k, v in json.loads(text).items()}
        else:
            verdicts[r.custom_id] = {k: False for k in CRITERIA}
    with open(out, "w") as f:
        for tr in _trials(results):
            tr["judge"] = verdicts.get(f"{tr['task_id']}-{tr['trial']}")
            f.write(json.dumps(tr) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    {"submit": submit, "collect": collect}[cmd](*args)
