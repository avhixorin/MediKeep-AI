import json

import mcp.types as types
from pydantic import BaseModel, ConfigDict

from app.agents.context import ExecutionContext
from app.mcp.tools._evidence import filter_to_verified_records
from app.pinecone_client import scoped_query

NAME = "get_document_chunks"

SCHEMA = types.Tool(
    name=NAME,
    description="Get every extracted text chunk for one specific record, in document order — use this to read a record's full content after finding it with search_records.",
    inputSchema={
        "type": "object",
        "properties": {"recordId": {"type": "string"}},
        "required": ["recordId"],
    },
)

# Pinecone's client requires a query vector even for a pure metadata-filter
# lookup; a zero vector makes the cosine score meaningless (fine — results
# are sorted by chunkIndex below, not by score) while the filter still
# does the real work of scoping to this exact record + authorized context.
_ZERO_VECTOR = [0.0] * 768


class _Args(BaseModel):
    model_config = ConfigDict(extra="ignore")
    recordId: str


async def run(args: dict, ctx: ExecutionContext) -> list[types.TextContent]:
    parsed = _Args(**args)

    matches = scoped_query(
        ctx,
        _ZERO_VECTOR,
        top_k=200,
        extra_filter={"recordId": {"$eq": parsed.recordId}},
    )
    verified = await filter_to_verified_records(ctx, matches)
    ordered = sorted(verified, key=lambda m: m["metadata"].get("chunkIndex", 0))

    if not ordered:
        return [types.TextContent(type="text", text=json.dumps({"chunks": [], "note": "No accessible chunks found for this record"}))]

    chunks = [
        {"chunkIndex": m["metadata"].get("chunkIndex"), "text": m["metadata"].get("chunkText")} for m in ordered
    ]
    return [types.TextContent(type="text", text=json.dumps({"recordId": parsed.recordId, "chunks": chunks}))]
