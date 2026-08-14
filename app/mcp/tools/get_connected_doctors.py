import json

import mcp.types as types

from app.agents.context import ExecutionContext
from app.node_client import get_connection_roster

NAME = "get_connected_doctors"

SCHEMA = types.Tool(
    name=NAME,
    description="List the doctor(s) connected to this patient — identity info only (name, specialization), never clinical content.",
    inputSchema={"type": "object", "properties": {}},
)


async def run(args: dict, ctx: ExecutionContext) -> list[types.TextContent]:
    entries = await get_connection_roster(ctx, "doctors")
    return [types.TextContent(type="text", text=json.dumps({"doctors": entries}))]
