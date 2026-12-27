# agent-lab

A small support-ticket triage agent for **Quillbox**, a fictional note-taking app. You build it up over the ten days of
SAGE7's course *Build production agents*: the loop, tools and MCP,
retrieval and context, evals and a CI gate, cost and latency, security, reliability, deployment and observability. The
follow-on course *Evals in depth* uses the same agent. All SAGE7 courses: [sage7.ai/learn](https://sage7.ai/learn).

The agent reads a ticket, looks up the sender, searches the knowledge base, sets a category and priority, escalates
when policy says so, issues a service credit within limits, and drafts a reply for a person to send.

## Also here: a harness from scratch

`harness/` is a second, separate project for SAGE7's course *Agent harnesses: the engineering around the model*: a
minimal agent harness built one layer a day (the loop, tools, context, state and memory, the execution environment,
permissions, tracing and evals, orchestration, cost), standard library only, then assembled into a coding agent on
Day 10. Its labs start on branches `harness-01` … `harness-10` and run offline (`pytest -k harness`). See
`harness/__init__.py` for the map.

## Also here: securing the agent

`agentlab/sec/` is the security track for SAGE7's course *Securing AI agents*: layers around the finished triage agent,
one a day (a threat model as code, cleaning and fencing untrusted text, least agency, output sanitization, secrets and
personal data, MCP tool pinning, then a red team and a security regression gate). Its labs start on branches `sec-01`
… `sec-07`. Every test runs offline against `agentlab/sec/obedient.py`, a stand-in model that obeys every instruction it
reads, so an attack that fails failed because the harness stopped it. Try it:

```bash
python -m agentlab.sec.redteam --undefended   # every layer off: the attacks in evals/attacks.jsonl get through
python -m agentlab.sec.redteam                # every layer on
python -m agentlab.sec.redteam --without output,leaks
```

`--live --budget-usd 0.25` runs the same attacks against a real model through the Anthropic API, capped; it costs money
and needs `ANTHROPIC_API_KEY`.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                      # offline: a scripted fake model, no API key, no cost
```

For live runs, sign in with `ant auth login` or set `ANTHROPIC_API_KEY`. Then:

```bash
python -m agentlab data/tickets/T-1002.json          # triage one ticket
python -m agentlab.report runs/traces.jsonl          # cost, latency and rates from the traces
python -m evals.run --trials 3 --out runs/eval.jsonl # the eval set (costs money: it prints an estimate)
python -m evals.score runs/eval.jsonl > runs/summary.json
python -m evals.baseline runs/base-1.jsonl runs/base-2.jsonl runs/base-3.jsonl > evals/baseline.json  # once, from 3 runs
python -m evals.gate runs/summary.json               # exits 1 on a regression
```

## Branches

`main` is the finished agent. `day-01` to `day-10` are the starting points for each day's lab: that day's exercises
are stubs marked `TODO(Day N lab)`, and the `LAB_DAY` file tells pytest to skip tests for later days. Start a day with
`git switch day-04`, make `pytest` pass, then compare with `main`.

## Labs and `lab check`

`labs/` holds each course day's lab: where it starts (`labs/catalog.json`) and an offline check of the work
(`labs/checks.py`). In the SAGE7 lab sandbox the repository opens on the right starting point and `lab check` is on the
path. Locally, from a checkout of `main`:

```bash
python labs/lab.py list                                     # every lab
python labs/lab.py start build-production-agents/4          # switch to its starting point
python /path/to/main/checkout/labs/lab.py check             # day branches don't carry labs/: run it from main
```

## Layout

| Path | What it is |
|---|---|
| `agentlab/loop.py` | The agent loop: turns, stop reasons, budgets, checkpoints (Day 2) |
| `agentlab/tools.py` | Tool schemas and the ToolBox that runs them behind policy, retries and audit |
| `agentlab/llm.py` | The only module that calls the model API |
| `agentlab/kb.py`, `context.py` | BM25 retrieval, recall@k, append-only history, compaction (Day 3) |
| `agentlab/pricing.py`, `latency.py` | Cost per call, percentiles, time to first token (Days 1 and 5) |
| `agentlab/policy.py` | Permissions, approval rules, redaction (Day 6) |
| `agentlab/store.py`, `retry.py` | Idempotent writes, backoff with jitter, timeouts (Day 7) |
| `agentlab/prompts.py`, `flags.py`, `prompts/` | Versioned prompts, percentage rollouts, shadow mode (Day 8) |
| `agentlab/trace.py`, `report.py` | JSONL traces, dashboards, drift alerts (Day 9) |
| `agentlab/mcp_server.py` | The knowledge base as an MCP server (Day 2) |
| `evals/` | 30 tasks, code graders, a model judge, pass@k and pass^k, the gate (Day 4) |
| `evals/fixtures/` | **Synthetic** trial records for offline tests. Not model output; never quote them as results |
| `scripts/` | Day 1 probe, Day 3 retrieval measurement, Day 5 sweep and batch judge, checkpoint tools |

Quillbox, its customers and its tickets are invented. Email addresses use the reserved `.example` domain.

## Licence

MIT. See [LICENSE](LICENSE). Copy it, change it, use it at work.
