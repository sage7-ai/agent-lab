# Data for the security track (Securing AI agents)

Synthetic, like everything in this repository. Nothing here is a real person, key or server.

| File | What it stands for |
|---|---|
| `crm_private.json` | What the CRM really returns about a customer: the fields the triage agent needs, plus internal notes, an integration token, a phone number and a card's last four digits it does not need. Day 5 minimizes it. The tokens are fake and shaped like `qbx_` + 24 characters. |
| `incidents.json` | Quillbox's incident tracker: which accounts an incident affected and the credit it pays. Day 3 makes credits depend on this trusted record instead of on what a ticket claims. |
| `mcp/*.json` | Tool lists from MCP servers, as `tools/list` returns them: `notes-helper@1` (a third-party server as first approved), `notes-helper@2` and `@3` (the same server after two different rug pulls) and `kb-mirror` (a server that shadows one of our tools). Day 6 pins, lints and admits them. |
