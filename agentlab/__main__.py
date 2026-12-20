"""python -m agentlab data/tickets/T-1001.json [--approve] [--trace runs/traces.jsonl] [--db runs/helpdesk.db]"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import Settings
from .run import triage
from .store import Store


def main() -> None:
    ap = argparse.ArgumentParser(description="Triage one support ticket with the agent.")
    ap.add_argument("ticket", help="path to a ticket JSON file")
    ap.add_argument("--trace", default="runs/traces.jsonl")
    ap.add_argument("--db", default="runs/helpdesk.db")
    ap.add_argument("--checkpoint", help="resume file; rerun with the same path to resume after a crash")
    ap.add_argument("--run-id", help="reuse a run ID when resuming")
    ap.add_argument("--approve", action="store_true", help="ask on the terminal before actions that need approval")
    ap.add_argument("--crm-failure-rate", type=float, default=0.0)
    a = ap.parse_args()

    ticket = json.loads(Path(a.ticket).read_text())
    Path(a.db).parent.mkdir(parents=True, exist_ok=True)
    approver = None
    if a.approve:
        approver = lambda name, args: input(f"Approve {name} {json.dumps(args)}? [y/N] ").strip().lower() == "y"
    settings = Settings.from_env()
    result, box = triage(ticket, settings, store=Store(a.db), trace_path=a.trace, checkpoint_path=a.checkpoint,
                         approver=approver, crm_failure_rate=a.crm_failure_rate, run_id=a.run_id)
    for act in box.actions:
        print(f"  {act.outcome:17} {act.tool} {json.dumps(act.input)[:100]}")
    print(f"status={result.status} turns={result.turns} cost=${result.cost_usd:.4f} models={sorted(set(result.models))}")
    print(result.final_text)


if __name__ == "__main__":
    main()
