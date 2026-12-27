import asyncio

import pytest

mcp = pytest.importorskip("mcp")

from mcp import Client  # noqa: E402

from agentlab.mcp_server import server  # noqa: E402


def test_mcp_server_lists_only_read_tools():
    """The server exposes the three read tools, list_kb_sections included (today's addition), and nothing that writes."""
    async def go():
        async with Client(server) as c:
            return {t.name: t for t in (await c.list_tools()).tools}
    tools = asyncio.run(go())
    assert sorted(tools) == ["get_kb_section", "list_kb_sections", "search_kb"]
    assert (tools["list_kb_sections"].description or "").strip(), "a tool the model can't read about is a tool it misuses"


def test_mcp_search_returns_the_right_section():
    """search_kb finds the section for an error code, and every ID it returns is one list_kb_sections lists."""
    async def go():
        async with Client(server) as c:
            found = await c.call_tool("search_kb", {"query": "E-SYNC-503 sync unavailable"})
            listed = await c.call_tool("list_kb_sections", {})
            return found, listed
    found, listed = asyncio.run(go())
    assert not found.is_error and not listed.is_error
    assert "e-sync-503" in str(found.content).lower()
    sections = listed.structured_content["result"] if isinstance(listed.structured_content, dict) else None
    assert isinstance(sections, list) and {"id", "title"} <= set(sections[0])
    ids = {s["id"] for s in sections}
    assert len(ids) == len(sections) == 19                       # every section of the 7 articles, once
    assert all(r["id"] in ids for r in found.structured_content["result"])
