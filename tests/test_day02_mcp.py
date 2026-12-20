import asyncio

import pytest

mcp = pytest.importorskip("mcp")

from mcp import Client  # noqa: E402

from agentlab.mcp_server import server  # noqa: E402


def test_mcp_server_lists_only_read_tools():
    async def go():
        async with Client(server) as c:
            return sorted(t.name for t in (await c.list_tools()).tools)
    assert asyncio.run(go()) == ["get_kb_section", "search_kb"]


def test_mcp_search_returns_the_right_section():
    async def go():
        async with Client(server) as c:
            return await c.call_tool("search_kb", {"query": "E-SYNC-503 sync unavailable"})
    result = asyncio.run(go())
    assert not result.is_error
    assert "e-sync-503" in str(result.content).lower()
