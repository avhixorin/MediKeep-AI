from contextlib import asynccontextmanager
from typing import AsyncGenerator

from mcp.client.session import ClientSession
from mcp.shared.memory import create_connected_server_and_client_session

from app.agents.context import ExecutionContext
from app.mcp.server import build_server


@asynccontextmanager
async def open_tool_session(
    ctx: ExecutionContext, *, allowed_tools: tuple[str, ...] | None = None
) -> AsyncGenerator[ClientSession, None]:
    """Opens a real MCP client/server session over an in-memory transport
    — genuine tools/list and tools/call JSON-RPC framing, just without a
    socket/subprocess in between (this is a single Python process, not a
    separate MCP microservice)."""
    server = build_server(ctx, allowed_tools=allowed_tools)
    async with create_connected_server_and_client_session(server) as session:
        await session.initialize()
        yield session
