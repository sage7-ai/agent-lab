"""The read-only tools as an MCP server, so any MCP client (an IDE, another agent) can use the same knowledge base. Day 2.

    python -m agentlab.mcp_server            # stdio transport

Only read tools are exposed (Day 2 adds list_kb_sections). Write tools stay inside the harness, behind its policy and audit log: a protocol makes a
tool reachable; it does not make it safe to reach.

Written for the MCP Python SDK 2.x, where the server class is MCPServer (it was FastMCP in 1.x).
"""
from __future__ import annotations

from mcp.server.mcpserver import MCPServer

from . import kb

server = MCPServer("quillbox-kb", instructions="Search Quillbox's support knowledge base.")
_index = kb.BM25(kb.load_chunks())
_chunks = {c.id: c for c in _index.chunks}


@server.tool()
def search_kb(query: str) -> list[dict]:
    """Search Quillbox's support knowledge base. Returns up to 3 sections with their IDs.

    Args:
        query: Keywords or an error code, for example 'E-SYNC-503 sync unavailable'.
    """
    return [{"id": c.id, "title": c.title, "text": c.text} for c in _index.search(query, k=3)]


# >>> lab day=2
@server.tool()
def list_kb_sections() -> list[dict]:
    """List every section of Quillbox's knowledge base: its ID (for get_kb_section) and its title."""
    return [{"id": c.id, "title": c.title} for c in _index.chunks]


# === stub
# <<< lab
@server.tool()
def get_kb_section(section_id: str) -> str:
    """Return the full text of one knowledge-base section by its ID, as returned by search_kb."""
    c = _chunks.get(section_id)
    if c is None:
        raise ValueError(f"no section {section_id!r}; call search_kb first")
    return f"## {c.title}\n{c.text}"


if __name__ == "__main__":
    server.run("stdio")
