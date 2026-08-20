import json

import mcp.types as types
from pydantic import BaseModel, ConfigDict

from app.agents.context import ExecutionContext
from app.agents.rerank import rerank
from app.mcp.tools._evidence import filter_to_verified_records
from app.pinecone_client import scoped_query
from app.providers.factory import get_embedding_provider

NAME = "search_records"

SCHEMA = types.Tool(
    name=NAME,
    description=(
        "Semantically search the authorized medical records for this connection. "
        "Returns relevant chunks of text with their source record's metadata."
    ),
    inputSchema={
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "What to search for, e.g. 'blood test results'"},
            "documentType": {
                "type": "string",
                "enum": ["PRESCRIPTION", "BLOOD_REPORT", "ECG_REPORT", "XRAY_REPORT", "SONOGRAPHY_REPORT", "OTHER"],
                "description": "Optional: restrict to one document type",
            },
            "limit": {"type": "integer", "description": "Max results to return (default 6, max 10)"},
        },
        "required": ["query"],
    },
)

# Deliberately: no patientId/doctorId/connectionId property exists in the
# schema above. There is nothing for the LLM to override — authorization
# comes only from the bound ExecutionContext.


class _Args(BaseModel):
    model_config = ConfigDict(extra="ignore")
    query: str
    documentType: str | None = None
    limit: int = 6


async def run(args: dict, ctx: ExecutionContext) -> list[types.TextContent]:
    extra_keys = set(args.keys()) - {"query", "documentType", "limit"}
    if extra_keys:
        # Tamper signal: something (usually a jailbreak attempt) tried to
        # pass identity fields as tool arguments. Log, never honor.
        import logging

        logging.getLogger(__name__).warning("search_records received unexpected args: %s", sorted(extra_keys))

    parsed = _Args(**args)
    top_n = max(1, min(parsed.limit, 10))

    [query_vector] = await get_embedding_provider().embed([parsed.query])

    extra_filter = {"documentType": {"$eq": parsed.documentType}} if parsed.documentType else {}
    candidates = scoped_query(ctx, query_vector, top_k=20, extra_filter=extra_filter)

    verified = await filter_to_verified_records(ctx, candidates)
    top = rerank(verified, parsed.query, top_n=top_n)

    results = [
        {
            "recordId": m["metadata"]["recordId"],
            "fileName": m["metadata"].get("fileName"),
            "documentType": m["metadata"].get("documentType"),
            "documentDate": m["metadata"].get("documentDate") or None,
            "chunkIndex": m["metadata"].get("chunkIndex"),
            "text": m["metadata"].get("chunkText"),
        }
        for m in top
    ]

    return [types.TextContent(type="text", text=json.dumps({"results": results}))]
