import json

import mcp.types as types
from pydantic import BaseModel, ConfigDict

from app.agents.context import ExecutionContext
from app.node_client import get_record

NAME = "get_record"

SCHEMA = types.Tool(
    name=NAME,
    description="Get the full metadata and extracted structured data for one specific record, by its recordId (as returned by search_records).",
    inputSchema={
        "type": "object",
        "properties": {"recordId": {"type": "string"}},
        "required": ["recordId"],
    },
)


class _Args(BaseModel):
    model_config = ConfigDict(extra="ignore")
    recordId: str


async def run(args: dict, ctx: ExecutionContext) -> list[types.TextContent]:
    parsed = _Args(**args)
    record = await get_record(ctx, parsed.recordId)
    if record is None:
        return [types.TextContent(type="text", text=json.dumps({"error": "Record not found or not accessible"}))]
    return [types.TextContent(type="text", text=json.dumps(record, default=str))]
