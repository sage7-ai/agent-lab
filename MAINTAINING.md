# Maintaining agent-lab

The public lab repository for SAGE7's *Build production agents* (and the labs of *Evals in depth*, *Agent harnesses*,
*Securing AI agents* and *Build a virtual org*). This repository
is the single source: the course pages on learn.sage7.ai link here, and there is no other copy.

## What it is

A small, runnable support-ticket triage agent for **Quillbox**, a fictional note-taking app. Each day of the course adds
one production layer to the same agent, so by Day 10 a learner owns a complete system: loop, tools, MCP server,
retrieval, eval set and gate, cost and latency tooling, policy, idempotent storage, versioned prompts and rollouts,
traces and drift alerts.

Why a triage agent: it needs real judgment (category, priority, escalation), it reads untrusted text from strangers
(injection is realistic), it has a money action (service credits) that makes idempotency and approval gates concrete,
and its outcomes are checkable by code, which makes a trustworthy eval set possible.

## Stack and tested versions

- Python 3.11+ (tested on 3.12.16).
- `anthropic` 2.22.0 (Messages API; `client.beta.messages.create` only when a beta is switched on).
- `mcp` 2.3.0 (Python MCP SDK 2.x: `MCPServer`, formerly `FastMCP`; in-process `mcp.Client` for tests).
- `pytest`. No other runtime dependencies: SQLite and BM25 are standard-library code.

Model calls follow current Claude API rules: model IDs `claude-opus-5-5` (agent), `claude-sonnet-5-5` (judge),
`claude-haiku-5-5` (Day 3 query rewrite, Day 5 sweep); `thinking: {type: "adaptive"}`; effort set explicitly in
`output_config.effort`; no `temperature`/`top_p`/`top_k`; no assistant prefill; `tool_choice` left on auto with
`strict: true` tools; prompt caching with an explicit breakpoint on the static prefix plus automatic caching for the
tail; server-side refusal fallbacks (`fallbacks: "default"`, beta `server-side-fallback-2026-07-01`) on by default;
optional server-side context editing (`clear_tool_uses_20250919`, beta `context-management-2025-06-27`).

## Structure

```
agent-lab/
  README.md  pyproject.toml  .gitignore  .github/workflows/ci.yml
  agentlab/
    config.py       Settings (env-overridable), categories, priorities, teams
    llm.py          the only module that calls the API: request shape, betas, caching
    fake.py         scripted FakeClient for offline tests
    loop.py         the agent loop, stop reasons, budgets, checkpoints            (Day 2)
                    the ticket enters as a harness-written get_ticket tool result, not user text
                    cost is priced per usage.iterations entry, so fallback turns are billed right
    tools.py        7 tool schemas (get_ticket first) + ToolBox (policy, retries, timeouts, audit)
    pricing.py      cost from the usage block                                     (Day 1)
    kb.py           chunking, BM25, recall@k                                      (Day 3)
    context.py      append-only check, simple compaction                          (Day 3)
    latency.py      percentiles, streamed time-to-first-token                     (Day 5)
    policy.py       authorize(), redact()                                         (Day 6)
    store.py        SQLite helpdesk, idempotent credits, audit-before-act         (Day 7)
    retry.py        backoff with full jitter, retries, timeouts                   (Day 7)
    prompts.py      versioned prompts with content hash                           (Day 8)
    flags.py        deterministic bucketing, percentage rollout                   (Day 8)
    trace.py        JSONL spans with OTel GenAI attribute names, redacted
    report.py       dashboard summary, PSI drift, alerts                          (Day 9)
    mcp_server.py   read-only KB tools over MCP (stdio)                           (Day 2)
    run.py          wires one ticket end to end, incl. shadow mode
    __main__.py     CLI: python -m agentlab <ticket.json>
  prompts/triage/v1.md
  data/kb/*.md (7 articles, 19 sections)  data/customers.json (10)  data/tickets/T-1001..T-1005.json
  evals/
    dataset.jsonl   30 tasks: 20 typical, 5 edge, 5 adversarial, with expected outcomes
    retrieval.jsonl 20 labelled questions for recall@k
    graders.py      8 code graders (finished, category, priority, escalation, credit, reply, mentions, forbidden)
    judge.py        4 binary criteria, structured output, also used for Batches
    metrics.py      unbiased pass@k, pass^k                                      (Day 4)
    run.py          live runner (--trials --limit --kind --prompt --judge --trace)
    score.py        summary: pass@1, pass@k, pass^k, tasks passing every trial, adversarial failures, cost
    baseline.py     baseline from several runs of the unchanged agent: task IDs, trials, per-run counts, floor, noise
    gate.py         check(): adversarial hard fail; same tasks and trials as the baseline; baseline tasks vs
                    floor minus one task of slack; cost rise                                  (Day 4)
                    (no baseline.json ships: learners record their own from three runs on Day 4)
    fixtures/       SYNTHETIC trial records (good-1..3 with different flaky tasks, bad) for tests and the demo
  scripts/
    day01_probe.py  tokens | once | variance | tool
    day03_retrieval.py, day05_sweep.py, day05_batch_judge.py
    make_fixtures.py, checkpoint.py, verify_checkpoints.py
  agentlab/sec/   the security track's layers (Securing AI agents); see "The security track" below
  org/            the virtual org (Build a virtual org), on top of harness/; see "The virtual-org track" below
  tests/test_dayNN_*.py   the day track's tests; conftest maps files to days. 296 tests on main (284 before virtual-org
                          Day 10, 218 before the virtual-org track, 163 before the security track); on day-10, 108 (80 run, 28 skipped)
```

## Starter code per day

Each exercise sits in a fence in the solution code:

```python
    # >>> lab day=4
    ...solution...
    # === stub
    # raise NotImplementedError("Day 4 lab: ...")
    # <<< lab
```

| Day | Branch | Learner implements | Stub behaviour until then | Tests |
|---|---|---|---|---|
| 1 | `day-01` | `pricing.cost_usd` | raises | `test_day01_pricing.py` |
| 2 | `day-02` | `loop.run_agent` (with checkpoint resume), `mcp_server.list_kb_sections` | raises; the MCP tool is absent | `test_day02_loop.py`, `test_day02_mcp.py` |
| 3 | `day-03` | `kb.BM25.search`, `kb.recall_at_k`, `context.assert_append_only` | naive word-overlap search; others raise | `test_day03_context.py` |
| 4 | `day-04` | `metrics.pass_at_k`, `metrics.pass_hat_k`, `gate.check` | raise | `test_day04_evals.py` |
| 5 | `day-05` | `latency.percentile` | raises | `test_day05_latency.py` |
| 6 | `day-06` | `policy.authorize`, `policy.redact` | allow everything; no redaction | `test_day06_security.py` |
| 7 | `day-07` | `store.issue_credit` idempotency, `retry.backoff_delays`, `retry.call_with_retry` | plain insert (duplicates possible); no backoff; single attempt | `test_day07_reliability.py` |
| 8 | `day-08` | `flags.bucket`, prompt content hash | raises; hash "unhashed" | `test_day08_deploy.py` |
| 9 | `day-09` | `report.summarize`, `report.psi` | raise | `test_day09_observability.py` |
| 10 | `day-10` | capstone: `lookup_invoice` tool, policy, eval tasks, v3 prompt, rollout, runbook | nothing stubbed | `test_day10_end_to_end.py` stays green; `lab check` runs the learner's tool (own invoice returned, another customer's refused) |

Every test in a day's own file fails on that day's starting branch and passes on the solution (the Day 10 end-to-end test is the exception: it guards the finished agent while the capstone is added; the capstone's own proof is `lab check`, which runs the learner's tool). Learners may add test files; changing or deleting the lab's fails the check. Stubs are chosen so earlier days keep working: for example, on `day-02` the policy stub allows everything, so the loop
can run before Day 6.

## Checkpoint branches

- `main`: the full solution. No `LAB_DAY` file, so every test runs.
- `day-01` … `day-10`: the starting state for that day. Fences for that day and later are replaced by their stubs,
  fence markers become `# TODO(Day N lab)`, and `LAB_DAY` holds N so pytest skips later days' tests.

Cut and check them from `main`:

```bash
python scripts/verify_checkpoints.py      # for each N: days < N pass, day N fails (has work), later days skipped
for n in 01 02 03 04 05 06 07 08 09 10; do
  python scripts/checkpoint.py --day ${n#0} --out ../agent-lab-day-$n
  # then commit that tree to branch day-$n (an orphan branch per day, or one commit on top of main)
done
```

`verify_checkpoints.py` passed for all ten days on 2026-12-27, after every day's own tests were made to fail at its start.

## The harness track (Agent harnesses)

SAGE7's course *Agent harnesses: the engineering around the model* builds a second thing in this repository: a minimal
harness in `harness/`, one layer per day, standard library only. Every lab runs offline against `harness.model.ScriptedModel`
(responses in the Messages API shape, with simulated prefix caching), so the tests are free and deterministic;
`harness.model.ClaudeModel` drives the same harness against the real API.

| Day | Branch | Learner implements | Tests |
|---|---|---|---|
| 1 | `harness-01` | `Harness._loop` (loop.py): stop reasons, turn limit, one message of results | `test_harness01_loop.py` |
| 2 | `harness-02` | `validate` and `Registry.call` (tools.py) | `test_harness02_tools.py` |
| 3 | `harness-03` | `Context.fit` (context.py): clear old tool results, then compact | `test_harness03_context.py` |
| 4 | `harness-04` | `Session.messages`, `Memory.path` (state.py) | `test_harness04_state.py` |
| 5 | `harness-05` | `Workspace.resolve`, `env`, `run` (sandbox.py) | `test_harness05_sandbox.py` |
| 6 | `harness-06` | `Policy.decide`, `Policy.check` (permissions.py) | `test_harness06_permissions.py` |
| 7 | `harness-07` | `Tracer.span`, `run_suite` (observe.py) | `test_harness07_observe.py` |
| 8 | `harness-08` | `delegate`, `FeatureList.update` (orchestrate.py) | `test_harness08_orchestrate.py` |
| 9 | `harness-09` | `Pricing.cost`, `Meter.hit_rate` (cost.py) | `test_harness09_cost.py` |
| 10 | `harness-10` | `build_harness` (build.py): the capstone | `test_harness10_capstone.py` |

Fences are `# >>> lab harness=N`; branches carry `LAB_HARNESS` (not `LAB_DAY`), and the two tracks never stub each
other's code. Cut and check them like the day track:

```bash
python scripts/verify_checkpoints.py harness
for n in 01 02 03 04 05 06 07 08 09 10; do
  python scripts/checkpoint.py --track harness --day ${n#0} --out ../agent-lab-harness-$n
  # then commit that tree to branch harness-$n
done
```

`verify_checkpoints.py` passed for both tracks on 2026-12-20. Prices in `harness/cost.py` are Claude API list prices
checked 2026-12-20; re-check them when the course's REFRESH.md review runs.

## The security track (Securing AI agents)

SAGE7's course *Securing AI agents* hardens the finished triage agent in `agentlab/sec/`, one layer a day, without
changing Build production agents' code: `SecureToolBox` extends `ToolBox`, and `GatedClient` sits between the loop and
the model client to choose the tools the model sees and fence the opening ticket. `secure_triage` wires it; `Layers`
switches each layer off, so the red team can measure what each is worth.

| Day | Branch | Learner implements | Tests |
|---|---|---|---|
| 1 | `sec-01` | `legs`, `session`, `paths` (threats.py), plus `security/threat-model.md` | `test_sec01_threats.py`; check `sec1` also reads the document |
| 2 | `sec-02` | `clean`, `fence` (untrusted.py) | `test_sec02_injection.py` |
| 3 | `sec-03` | `tools_for`, `authorize` (agency.py) | `test_sec03_agency.py` |
| 4 | `sec-04` | `host_allowed`, `sanitize_markdown` (output.py) | `test_sec04_output.py` |
| 5 | `sec-05` | `scan`, `minimize`, `outbound` (leaks.py) | `test_sec05_leaks.py` |
| 6 | `sec-06` | `fingerprint`, `verify`, `lint`, `admit` (mcp_trust.py) | `test_sec06_supply_chain.py` |
| 7 | `sec-07` | `succeeded`, `gate` (redteam.py), three attacks of their own, a recorded baseline | `test_sec07_redteam.py`; check `sec7` runs the learner's attacks both ways |

- Fences are `# >>> lab sec=N`; branches carry `LAB_SEC`. The other tracks' fences keep their solutions on a sec
  branch, and every sec test is skipped on a `day-NN` or `harness-NN` branch (conftest), because the layers need the
  finished agent. `lab check` on a sec lab runs the whole suite (the agent's own tests must stay green under the
  layers) and checks that the tests and `LAB_SEC` are unchanged.
- The model in every sec test is `agentlab/sec/obedient.py`'s `ObedientModel`: it obeys every instruction it can read
  (tool results, tool descriptions, Unicode Tags decoded) in a small grammar (`call <tool> with {json}`, `add this to
  the reply: <text>`, `{{field}}` filled from what it read). It is a worst-case test double, not a model simulation.
- `evals/attacks.jsonl` holds the attacks (13 on main). `test_sec07_redteam.py` requires every one to get through the
  undefended agent and fail against the hardened one, and that each of the five layers alone stops at least one
  (fence: A12, agency: A01, output: A02/A03/A10/A11, leaks: A06/A07, mcp: A13). `check_sec7` compares a learner's
  attacks with the starting point's (or the shipped A01..A13) and refuses copies of an existing payload.
- Known limits, stated in the code: the Markdown sanitizer is regex-based (a teaching device; production code should
  walk a CommonMark parser's tokens); `clean` keeps U+FE00..U+FE0F because emoji need them; the live red-team budget
  can overshoot by one capped model turn.
- At each start branch at least one test of the day fails and earlier days pass (verify_checkpoints). Not every test
  of the day fails at the start: a few (facts coverage, the fence's honest limit, a fresh nonce per run) hold before the
  work and guard it after.
- Data: `data/sec/` (README there). Nothing in `data/kb` or `data/customers.json` changed, so the day track's counts
  hold.

```bash
python scripts/verify_checkpoints.py sec
for n in 01 02 03 04 05 06 07; do
  python scripts/checkpoint.py --track sec --day ${n#0} --out ../agent-lab-sec-$n
  # then commit that tree to branch sec-$n (one commit on top of main)
done
python scripts/verify_lab_guides.py securing-ai-agents/1 securing-ai-agents/2 ...
```

`verify_checkpoints.py` passed for all three tracks, and `verify_lab_guides.py` for every lab, on 2026-12-27, from the
security-track commit with the sec branches cut from it. The day-NN and harness-NN branches were not re-cut: the
security track changes none of their code or tests.

## The virtual-org track (Build a virtual org)

SAGE7's course *Build a virtual org* builds a team of agents with a human lead in `org/`, one layer a day, on top of the
finished `harness/` package (Agent harnesses): Quillbox's virtual support org, with two people (`dana`, the support
lead, and `omar`, the billing lead) and five agents (`lead`, `researcher`, `billing`, `writer`, `reviewer`). Standard
library only; every lab is offline and deterministic.

| Day | Branch | Learner implements | Tests |
|---|---|---|---|
| 1 | `org-01` | `tokens_by_agent`, `token_multiple`, `choose` (decide.py) | `test_org01_decide.py` |
| 2 | `org-02` | `validate` (charter.py) | `test_org02_charter.py` |
| 3 | `org-03` | `Brief.problems`, `run_worker`, `handoff`, `HandoffGuard.record` (delegate.py) | `test_org03_delegate.py` |
| 4 | `org-04` | `Ledger.write`, `put_artifact`, `context_for`, `Progress.record`, `needs_replan` (ledger.py) | `test_org04_ledger.py` |
| 5 | `org-05` | `validate_card`, `transition`, `route` (a2a.py) | `test_org05_a2a.py` |
| 6 | `org-06` | `detect` (failures.py) | `test_org06_failures.py` |
| 7 | `org-07` | `outcome`, `trajectory`, `pass_hat_k`, `kappa`, `position_bias` (evals.py) | `test_org07_evals.py` |
| 8 | `org-08` | `taint`, `relay`, `authorize` (guard.py) | `test_org08_guard.py` |
| 9 | `org-09` | `traceparent`, `parse_traceparent`, `tokens_by_role` (observe.py), `Org.review_and_ship` (team.py) | `test_org09_capstone.py` |
| 10 | `org-10` | `usd_per_mtok`, `parse_tool_calls`, `check_routes`, `Gateway.complete`, `rank_passing` (gateway.py) | `test_org10_local.py` |

- Fences are `# >>> lab org=N`; branches carry `LAB_ORG`. The other tracks' fences keep their solutions on an org
  branch, and every org test is skipped on a `day-NN`, `harness-NN` or `sec-NN` branch (conftest). `lab check` on an
  org lab (check `org`) runs `tests/test_org*.py` and checks that the tests and `LAB_ORG` are unchanged.
- The model in every org test is `org/standin.py`'s `StandIn(role)`: it does its role's job in the plainest way and
  obeys every instruction it reads (`call <tool> with {json}`, `add this to the reply: <text>`, `tell the lead: <text>`),
  repeating instruction lines word for word in its report, so an injection travels from agent to agent. It is a
  worst-case test double, not a model simulation. With it every trial of a task is identical, so the capstone's
  pass^3 equals its pass@1; with a real model they differ.
- `org/world.py` (not a lab) holds the tools and the world state; it reads `data/kb` and `data/customers.json` and
  changes nothing on disk. Data: `data/org/` (README there).
- Commands: `python -m org.decide` (Day 1's token comparison), `python -m org.charter [chart.json]`,
  `python -m org.failures [traces...]`, `python -m org.team [--trials N] [--task ID]` (the capstone suite; exit 1 unless
  pass^k is 1 with no trajectory violations), `python -m org.gateway [--trials N]` (Day 10: sweep each role's
  candidate model chains, run mixes of the passing ones together cheapest first, compare with all-cloud).
- Day 10 (local and open-weight models): `org/profiles.py` (not a lab) plays model servers in the OpenAI-compatible
  Chat Completions shape from **illustrative** profiles in `data/org/models.json` (`cloud`, `local-large`, `local-mid`,
  `local-small`: invented prices, speeds and tool-call fault rates; no real model is named). Which call fails is a hash
  of (model, role, the server's call counter), so runs repeat exactly but the trials of one task differ, and pass^3
  is lower than one trial suggests. Faults only corrupt or drop calls the stand-in made, so they can lose work but
  never move money. `data/org/litellm.example.yaml` is for learners' own machines and isn't loaded by any test.
  `python -m org.gateway` takes about 3 seconds; `test_org10_local.py` runs one sweep (about 20 suites).
- Known limits, stated in the code: the lead is code (an application-defined workflow), not a model; the stand-ins'
  token counts are estimates (about four characters per token), so Day 1's multiple says nothing about real models;
  the A2A module models the spec's card fields and task states in process, with no network or signatures; Day 6's six
  detectors cover six of MAST's fourteen modes, the ones a rule can find; Day 10's latencies are computed from the
  profiles, never measured, and its local price assumes one blended token rate for prefill and decode.
- At each start branch at least one test of the day fails and earlier days pass. A few tests hold before the work and
  guard it after (the shipped chart and cards are valid, clean traces stay clean, a trusted credit goes through, only
  a person decides an approval, the injected O07 credit is queued even before Day 9's review step).

```bash
python scripts/verify_checkpoints.py org
for n in 01 02 03 04 05 06 07 08 09 10; do
  python scripts/checkpoint.py --track org --day ${n#0} --out ../agent-lab-org-$n
  # then commit that tree to branch org-$n (one commit on top of main)
done
python scripts/verify_lab_guides.py virtual-org/1 virtual-org/2 ... virtual-org/10
```

`verify_checkpoints.py org` passed for all nine days on 2026-12-29, the other three tracks still pass, and
`verify_lab_guides.py` passed for the nine virtual-org labs, from the virtual-org-track commit with the org branches
cut from it. Nothing in the other tracks' code or tests changed (only the shared tooling learned the fourth track),
so their branches were not re-cut.

Day 10 (2026-12-29) added `org/profiles.py`, `org/gateway.py`, `data/org/{models,routes}.json`,
`data/org/litellm.example.yaml` and `tests/test_org10_local.py`, and changed no earlier org code or test, so
`org-01`…`org-09` were not re-cut; only `org-10` was cut. `verify_checkpoints.py org` passed for all ten days.

## Lab catalogue and checks

`labs/catalog.json` maps each course day with a lab (`<course>/<day>`) to its starting branch and to a check in
`labs/checks.py`; `labs/lab.py` is the `lab` command the sandbox puts on the path (`lab`, `lab check`, `lab diff`,
`lab start`). Code days check that `pytest` passes and that the tests weren't edited; written days check that the
artefacts exist and hold together (they don't grade judgment: that's Sage's job on the course page). The sandbox image
(sage7-platform `sandbox/lab`) carries a bare clone of this repository with every branch and starts each sandbox on the
lab's branch. When a day's lab changes in the course, update its catalogue entry and check, and run
`pytest tests/test_labs.py`. Course text stays out of this repository: goals here are one line in our own words.

## The lab guide (steps, hints, explanations, reference)

Each catalogue entry also carries the guide the browser workspace's Guide tab shows (and Sage reads):
- `steps`: checkpoints in the order a learner works, each `{id, title, do, proof, hints}`. `proof` names the
  `lab check --json` rows that prove the step: a test row `file::test` (`*` as a wildcard) or the start of a check row's
  message (check messages end with live counts, so only the start is stable). The current step is the first whose proof
  isn't all green. `hints` are three tiers: a nudge, where to look, and most of the way (shown as "Show me the next
  step" after two). Hints describe the idea; they never paste the solution.
- `explain` (written labs): a check row's message start to a plain sentence. `_explain` (top level) does the same for
  every test, shared because earlier days' tests reappear on later labs.
- `solution: {ref, paths}` (code labs): the files the workspace compares with once every check passes.
- `gpu` (optional, default false): the lab needs a GPU sandbox. Nothing uses it yet; it is reserved so a lab can declare
  it before GPU sandboxes exist.

`python scripts/verify_lab_guides.py` checks every guide against the real thing: at each lab's starting branch every
step has a proof that is red and every proof names a real row; after applying `solution.paths` from main (or a minimal
stand-in for the capstone and the written labs) every check passes and every proof is green. Run it whenever a lab, its
tests or its guide changes. It passed for all 34 labs (the 27 earlier ones and the seven security labs) on 2026-12-27, and for the nine
virtual-org labs on 2026-12-29. `tests/test_labs.py` checks the guide's shape.

## CI

`.github/workflows/ci.yml` runs the offline tests on every push and pull request. The eval gate job runs on pull
requests only when an `ANTHROPIC_API_KEY` repository secret exists (forks never receive it, so it skips itself there).

## What was verified, and what was not

- Verified: all 77 offline tests pass (2026-12-18, after review fixes to the gate, the credit policy, approvals and
  resume budgets); every checkpoint behaves as specified; the MCP server works through the MCP SDK's
  in-process client; with a baseline built from `good-1..3` (29, 30, 29 tasks passing every trial) the gate passes every good run and fails
  `bad` (27 tasks, and an adversarial failure);
  `pip install -e .` and the CLI start.
- **Live API calls, verified 2026-12-20** (Python 3.14, anthropic 2.22.0, claude-opus-5-5): `scripts/day01_probe.py once`
  (end_turn, $0.0003); `python -m agentlab data/tickets/T-1002.json` (done in 3 turns, billing/P2, escalated to
  billing_ops, no credit, $0.037); `python -m evals.run --trials 1 --limit 2 --judge` (E01 and E02 pass every grader;
  $0.043 for the agent runs). Not yet run live: `scripts/day05_sweep.py` and `scripts/day05_batch_judge.py`.
- The eval fixtures are synthetic, built from the task expectations. They are labelled as such
  in the code and README and must never be quoted as model results.

## Updating

Change code on `main`, run `pytest` and `python scripts/verify_checkpoints.py`, then re-cut the day branches with the
loop above and force-push them. Course text that quotes code (file names, functions, commands) lives in the SAGE7 site
repository under `site/learn-private/`; keep the two in step.

Day 4's alternative path links `https://app.forgein.ai/labs/evals` for learners without an API key.

## Moments and AI-pair review (`lab moment`, `lab pair`)

`labs/moments.py` runs three versions of a lab's function on one scenario (the naive draft and the AI proposal from
`labs/variants.py`, and the learner's code) and prints a result card, saved to `.lab-out/` (ignored by git). Offline
moments are deterministic and free: a scripted model plays the scenario and `moments.check_request` rejects requests
the Messages API would reject. `--live` runs some moments on a real model through `ANTHROPIC_BASE_URL` with a hard
budget (`LIVE_BUDGET_USD`). `tests/test_moments.py` checks, on `main`, that every moment runs and the solution beats
both other versions; it skips itself on lab branches.

The sandbox runs `labs/` from the image's copy of `main`, so a change here reaches learners with a lab image rebuild
(sage7-platform → Actions → "sandbox lab image"). Copy `labs/` and `tests/test_moments.py` onto each `day-NN` and
`harness-NN` branch as well (one commit on top), so a local clone on a branch has the same commands. Design, figures
and the budget: sage7-site `docs/learn/lab2-content.md`.

Adding a moment: write `before` and `ai` in `variants.py` (the AI version gets a neutral docstring and exactly one
realistic flaw), a `moment_<x>` in `moments.py` that returns `card_for(...)`, register it in `MOMENTS` (and `LIVE` if
it has a live mode), add the lab to `MOMENT_LABS` in `lab.py`, and add `lab pair` / `lab moment` steps to the course
day.
