"""Wires the pieces together for one ticket: settings, prompt version, policy context, tools, tracing, the loop."""
from __future__ import annotations

from pathlib import Path

from . import flags, llm, loop, policy
from .config import Settings
from .prompts import load_prompt
from .store import Store
from .tools import ToolBox, load_customers
from .trace import Tracer


def triage(ticket: dict, settings: Settings, client=None, store: Store | None = None,
           trace_path: str | Path | None = None, checkpoint_path: str | Path | None = None,
           approver=None, crm_failure_rate: float = 0.0, run_id: str | None = None) -> tuple[loop.RunResult, ToolBox]:
    client = client or llm.make_client()
    store = store or Store()
    customer = load_customers().get(ticket["from"].lower())
    ctx = policy.RunContext(ticket_id=ticket["id"], requester_email=ticket["from"],
                            requester_plan=customer["plan"] if customer else None,
                            auto_credit_limit_usd=settings.auto_credit_limit_usd)
    version = flags.choose_prompt_version(ticket["id"], settings)
    prompt = load_prompt(version)
    kw = {"run_id": run_id} if run_id else {}
    box = ToolBox(store=store, ctx=ctx, approver=approver, crm_failure_rate=crm_failure_rate,
                  timeout_s=settings.tool_timeout_s, ticket=ticket, **kw)
    tracer = Tracer(trace_path, box.run_id, base={"env": settings.env, "ticket_id": ticket["id"]})
    result = loop.run_agent(client, settings, prompt, ticket, box, tracer, loop.Checkpoint(checkpoint_path))
    tracer.span("run", 0, status=result.status, turns=result.turns, cost_usd=round(result.cost_usd, 6),
                prompt_version=prompt.version, prompt_sha=prompt.sha)

    if settings.shadow and settings.candidate_prompt_version and version != settings.candidate_prompt_version:
        # Shadow: run the candidate on the same ticket, act on nothing, record what it would have done.
        shadow_box = ToolBox(store=store, ctx=ctx, dry_run=True, timeout_s=settings.tool_timeout_s, ticket=ticket)
        shadow_prompt = load_prompt(settings.candidate_prompt_version)
        shadow_tracer = Tracer(trace_path, shadow_box.run_id, base={"env": settings.env, "ticket_id": ticket["id"],
                                                                    "shadow": True})
        shadow = loop.run_agent(client, settings, shadow_prompt, ticket, shadow_box, shadow_tracer)
        shadow_tracer.span("run", 0, status=shadow.status, turns=shadow.turns, cost_usd=round(shadow.cost_usd, 6),
                           prompt_version=shadow_prompt.version, prompt_sha=shadow_prompt.sha)
    return result, box
