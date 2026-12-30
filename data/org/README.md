# Data for the virtual-org track (Build a virtual org)

Synthetic, like everything in this repository. No person, company, host or agent here is real; `quillbox.example`
and the other `.example` domains are reserved names that resolve nowhere.

| File | What it stands for |
|---|---|
| `quillbox.json` | Quillbox's virtual support org: two people (`dana`, the support lead, and `omar`, the billing lead) and five agents (`lead`, `researcher`, `billing`, `writer`, `reviewer`), each with its mission, tools, the ledger keys it reads and writes, its human owner and where it escalates. Day 2 validates it; every later day runs on it. |
| `cards/billing.json`, `cards/research.json` | A2A 1.0-shaped Agent Cards for two agents (Day 5). |
| `traces/*.jsonl` | Nine traces of the team at work, one event per line, each labelled in its first line with the MAST failure modes it shows (two are clean). Day 6 detects them. Schema in `org/failures.py`. |
| `tasks.jsonl` | The capstone's eval suite (Day 9): eight work orders, six typical and two adversarial, each with a ticket, an optional credit the support lead approved, and `expect` (credit total, shipped or not, phrases the reply must or must not contain, escalated or not). |
| `models.json` | Day 10's model profiles: `cloud`, `local-large`, `local-mid` and `local-small`. **Illustrative**: invented prices, server costs, speeds and tool-call fault rates, not measurements of any real model, server or GPU. Replace them with your own before deciding anything. |
| `routes.json` | Day 10's gateway routes: `num_retries`, the reference mix, and the candidate model chains (primary, then fallbacks in order) the sweep tries for each role. |
| `litellm.example.yaml` | Not used by any test: a starting LiteLLM proxy config for running the same routes against real local servers on your own machine (Day 10, optional). |

The help centre and customers are the triage agent's own `data/kb/*.md` and `data/customers.json`, read-only.
