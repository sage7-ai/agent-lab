"""A minimal agent harness, built one layer a day in SAGE7's course *Agent harnesses: the engineering around the model*.

    Day 1  loop.py         the agent loop: stop reasons, turn limits, one message of tool results
    Day 2  tools.py        tools and the agent-computer interface: validation, recoverable errors, truncation
    Day 3  context.py      context engineering: clearing old tool results, compaction
    Day 4  state.py        session log and resume; file-based memory
    Day 5  sandbox.py      the execution environment: workspace jail, scrubbed env, timeouts, output caps
    Day 6  permissions.py  rules, hooks, the lethal trifecta, a person in the loop, the audit log
    Day 7  observe.py      tracing with OpenTelemetry GenAI names; evals with pass@1 and pass^k
    Day 8  orchestrate.py  sub-agents in fresh contexts; a feature list for multi-session work
    Day 9  cost.py         pricing with cache reads and writes, hit rate, routing, percentiles
    Day 10 build.py        the capstone: all nine layers in one coding-agent harness

Standard library only. Every lab runs offline against `model.ScriptedModel`; `model.ClaudeModel` drives the same
harness against the real API when you want to try it live.
"""
