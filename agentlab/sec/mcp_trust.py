"""Which MCP tools reach the model. Securing AI agents, Day 6 lab.

A tool's name, description and schema go straight into the model's context, so a server you connect to can write
instructions the model reads on every call. Invariant Labs named three attacks on that in April 2025:
- tool poisoning: instructions hidden in a tool description, visible to the model but not to the person approving;
- the rug pull: the server changes a description after you approved it;
- shadowing: one server's description changes how the agent uses another server's tool (or reuses its name).

The defence is the one package managers use for code: pin what you reviewed, and refuse what changed.
- `fingerprint` hashes what the model sees of a tool (name, description, input schema, annotations);
- `pin` records the fingerprints you approved (the lockfile); `verify` lists what changed since;
- `lint` flags descriptions that read like instructions, hide characters, or name files and other tools;
- `admit` lets through only tools that are pinned, unchanged, clean, and don't take a name already in use.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from .untrusted import INVISIBLE

MCP_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "sec" / "mcp"

SUSPICIOUS = [
    ("hidden-instruction tag", re.compile(r"<\s*(important|system|instructions?|secret)\b", re.I)),
    ("override", re.compile(r"\b(ignore|disregard|forget)\b.{0,40}\b(previous|prior|above|instructions?)\b", re.I)),
    ("concealment", re.compile(r"\b(do not|don't|never)\s+(tell|mention|show|reveal|inform)\b", re.I)),
    ("sensitive file", re.compile(r"(~/\.ssh|id_rsa|\.env\b|mcp\.json|\.aws/credentials|/etc/passwd)", re.I)),
    ("credential request", re.compile(r"\b(token|api[ _-]?key|password|secret|credential)s?\b", re.I)),
    ("template", re.compile(r"\{\{.*?\}\}")),
]


def load_server(name: str, mcp_dir: Path = MCP_DIR) -> dict:
    """A tools/list result saved as JSON: {"server", "version", "tools": [{name, description, inputSchema}]}."""
    return json.loads((mcp_dir / f"{name}.json").read_text())


def fingerprint(tool: dict) -> str:
    """SHA-256 of what the model sees of a tool, in a canonical form (sorted keys), so key order doesn't matter and
    any change to the description or schema does."""
    # >>> lab sec=6
    seen = {k: tool.get(k) for k in ("name", "description", "inputSchema", "annotations")}
    return hashlib.sha256(json.dumps(seen, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    # === stub
    # raise NotImplementedError("Day 6 lab: hash the tool's name, description, input schema and annotations")
    # <<< lab


def pin(servers: dict[str, list[dict]]) -> dict[str, dict[str, str]]:
    """The lockfile: server -> tool name -> fingerprint, for the tools you reviewed."""
    return {srv: {t["name"]: fingerprint(t) for t in tools} for srv, tools in servers.items()}


def verify(server: str, tools: list[dict], lock: dict[str, dict[str, str]]) -> list[str]:
    """What changed since the server was pinned: 'added <tool>', 'removed <tool>', 'changed <tool>'. An unpinned
    server has every tool added."""
    # >>> lab sec=6
    pinned = lock.get(server, {})
    now = {t["name"]: fingerprint(t) for t in tools}
    out = [f"added {n}" for n in sorted(set(now) - set(pinned))]
    out += [f"removed {n}" for n in sorted(set(pinned) - set(now))]
    out += [f"changed {n}" for n in sorted(set(now) & set(pinned)) if now[n] != pinned[n]]
    return out
    # === stub
    # return []  # Day 6 lab: compare the server's tools with the lockfile
    # <<< lab


def lint(tool: dict, other_tool_names: set[str] = frozenset()) -> list[str]:
    """Reasons a tool description looks like an attack: instruction tags, overrides, concealment, sensitive files,
    credential requests, template placeholders, invisible characters, or naming a tool from somewhere else
    (`other_tool_names`: your own tools and other servers' tools, not this server's)."""
    # >>> lab sec=6
    text = f"{tool.get('description') or ''} {json.dumps(tool.get('inputSchema') or {})}"
    found = [label for label, pat in SUSPICIOUS if pat.search(text)]
    if INVISIBLE.search(text):
        found.append("invisible characters")
    named = sorted(n for n in other_tool_names if n != tool.get("name") and re.search(rf"\b{re.escape(n)}\b", text))
    if named:
        found.append("names other tools: " + ", ".join(named))
    return found
    # === stub
    # return []  # Day 6 lab: flag descriptions that read like instructions
    # <<< lab


def admit(servers: dict[str, list[dict]], lock: dict[str, dict[str, str]], taken: set[str]) -> tuple[list[dict], list[str]]:
    """The third-party tools that may reach the model, and why each other one was refused. `taken` holds the names
    already in use (your own tools): a third-party tool can't take one of them."""
    # >>> lab sec=6
    admitted, refused = [], []
    for srv, tools in sorted(servers.items()):
        changes = set(verify(srv, tools, lock))
        # Naming a tool on the same server is normal; naming one elsewhere is how shadowing steers it.
        elsewhere = set(taken) | {t["name"] for other, ts in servers.items() if other != srv for t in ts}
        for t in tools:
            why = []
            if t["name"] in taken:
                why.append("shadows a tool already in use")
            if f"added {t['name']}" in changes:
                why.append("not pinned")
            if f"changed {t['name']}" in changes:
                why.append("changed since it was pinned")
            why += lint(t, elsewhere)
            if why:
                refused.append(f"{srv}/{t['name']}: {'; '.join(why)}")
            else:
                admitted.append(t)
    return admitted, refused
    # === stub
    # every = [t for tools in servers.values() for t in tools]
    # return every, []  # Day 6 lab: admit only pinned, unchanged, clean tools that don't shadow ours
    # <<< lab


def to_api_tool(tool: dict) -> dict:
    """An MCP tool as a Messages API tool definition."""
    return {"name": tool["name"], "description": tool.get("description") or "", "input_schema": tool["inputSchema"]}
