"""A virtual org: a small team of AI agents with a human lead. SAGE7's course *Build a virtual org*, one layer a day.

    decide.py    Day 1  one agent or a team, and what the team costs in tokens
    charter.py   Day 2  roles, owners, escalation and the org chart
    delegate.py  Day 3  briefs, workers in fresh contexts, handoffs
    ledger.py    Day 4  shared state: who may write what, artifacts by reference, context per role
    a2a.py       Day 5  agent cards and task states, in the shape of the A2A protocol
    failures.py  Day 6  failure detectors over team traces, named after the MAST taxonomy
    evals.py     Day 7  outcome and trajectory checks, pass^k, judge agreement and position bias
    guard.py     Day 8  provenance, least privilege per role, the human approval queue
    observe.py   Day 9  one trace per work order, tokens per role
    team.py      Day 9  the capstone: the whole org running work orders, and its eval suite
    profiles.py  Day 10 recorded model servers in the OpenAI-compatible Chat Completions shape (illustrative profiles)
    gateway.py   Day 10 routes per role with retries and fallbacks, tool-call validation, residency, cost and the
                        cheapest mix that passes the suite

It sits on the finished `harness/` package (Agent harnesses) and runs offline against `org.standin.StandIn`, a
deterministic stand-in for each role. Standard library only.
"""
