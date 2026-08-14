import json

import mcp.types as types

from app.agents.context import ExecutionContext
from app.node_client import get_connection_roster

NAME = "get_connected_patients"

SCHEMA = types.Tool(
    name=NAME,
    description="List the patient(s) connected to this doctor — identity info only, never clinical content. Only meaningful when the requesting user is a doctor; Node rejects this for a patient-initiated request.",
    inputSchema={"type": "object", "properties": {}},
)


async def run(args: dict, ctx: ExecutionContext) -> list[types.TextContent]:
    entries = await get_connection_roster(ctx, "patients")
    return [types.TextContent(type="text", text=json.dumps({"patients": entries}))]
