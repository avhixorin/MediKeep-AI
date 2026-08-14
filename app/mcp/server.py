import logging

import mcp.types as types
from mcp.server.lowlevel import Server

from app.agents.context import ExecutionContext
from app.mcp.tools import ALL_TOOLS

logger = logging.getLogger(__name__)


def build_server(ctx: ExecutionContext, *, allowed_tools: tuple[str, ...] | None = None) -> Server:
    """Builds a fresh MCP Server for exactly one chat request (and,
    within it, is further narrowed per-agent by the harness's
    ToolRegistry allowlist). Rebuilding per request — rather than reusing
    one long-lived Server — means there is no shared mutable state that
    could ever leak authorization context between concurrent requests;
    every handler below closes directly over this specific ctx."""
    tools = {name: tool for name, tool in ALL_TOOLS.items() if allowed_tools is None or name in allowed_tools}

    server: Server = Server("medikeep-mcp")

    @server.list_tools()
    async def list_tools() -> list[types.Tool]:
        return [tool.schema for tool in tools.values()]

    @server.call_tool()
    async def call_tool(name: str, arguments: dict) -> list[types.TextContent]:
        tool = tools.get(name)
        if tool is None:
            raise ValueError(f"Unknown or unauthorized tool: {name}")
        return await tool.run(arguments, ctx)

    return server
