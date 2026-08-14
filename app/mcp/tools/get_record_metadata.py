import json

import mcp.types as types
from pydantic import BaseModel, ConfigDict

from app.agents.context import ExecutionContext
from app.node_client import get_record

NAME = "get_record_metadata"

SCHEMA = types.Tool(
    name=NAME,
    description=(
        "Cheap existence/status check for one record: type, date, filename, "
        "processing status — without the full structured data get_record returns."
    ),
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

    metadata = {
        "recordId": record["recordId"],
        "fileName": record["fileName"],
        "documentType": record["documentType"],
        "documentDate": record["documentDate"],
        "processingStatus": record["processingStatus"],
    }
    return [types.TextContent(type="text", text=json.dumps(metadata, default=str))]
