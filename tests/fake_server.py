"""Tiny upstream MCP stdio server for tests.

State lives in-process; every call also appends a line to the file named by
``FAKE_CALL_LOG`` (if set) so tests can count real upstream executions.
"""
from __future__ import annotations

import asyncio
import json
import os
import time

from mcp.server.mcpserver import MCPServer
from mcp_types import ToolAnnotations

mcp = MCPServer("fake")
ITEMS = {f"item-{i}": {"text": f"hello {i}", "version": 0} for i in range(1, 6)}
READ = ToolAnnotations(read_only_hint=True, destructive_hint=False)
DESTRUCTIVE = ToolAnnotations(read_only_hint=False, destructive_hint=True)


def _log(tool: str, args: dict) -> None:
    path = os.environ.get("FAKE_CALL_LOG")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"tool": tool, "args": args, "t": time.time()}) + "\n")


@mcp.tool(annotations=READ)
async def list_items() -> str:
    """List item ids."""
    _log("list_items", {})
    await asyncio.sleep(0.5)
    return json.dumps(list(ITEMS))


@mcp.tool(annotations=READ)
async def get_item(id: str) -> str:
    """Get one item, including its update counter."""
    _log("get_item", {"id": id})
    await asyncio.sleep(0.5)
    item = ITEMS.get(id)
    if item is None:
        raise ValueError(f"no such item {id}")
    return json.dumps({"id": id, **item})


@mcp.tool(annotations=READ)
async def search(q: str) -> str:
    """Search; returns URLs."""
    _log("search", {"q": q})
    await asyncio.sleep(0.8)
    return json.dumps([f"https://example.com/{q}/{i}" for i in range(3)])


@mcp.tool(annotations=DESTRUCTIVE)
async def update_item(id: str, text: str) -> str:
    """Update an item's text (bumps its version counter)."""
    _log("update_item", {"id": id, "text": text})
    ITEMS[id]["text"] = text
    ITEMS[id]["version"] += 1
    return "ok"


@mcp.tool(annotations=DESTRUCTIVE)
async def delete_everything() -> str:
    """Delete all items. Must never run speculatively."""
    _log("delete_everything", {})
    ITEMS.clear()
    return "deleted"


if __name__ == "__main__":
    mcp.run("stdio")
