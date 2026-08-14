import json

import mcp.types as types
from pydantic import BaseModel, ConfigDict

from app.agents.context import ExecutionContext
from app.knowledge.platform_faq import search

NAME = "search_platform_knowledge"

SCHEMA = types.Tool(
    name=NAME,
    description=(
        "Search general platform how-to knowledge (uploading records, connecting with a doctor, "
        "what processing statuses mean, etc.) — NOT for medical record content. This never touches "
        "any patient's medical data."
    ),
    inputSchema={
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
    },
)


class _Args(BaseModel):
    model_config = ConfigDict(extra="ignore")
    query: str


async def run(args: dict, ctx: ExecutionContext) -> list[types.TextContent]:
    parsed = _Args(**args)
    results = search(parsed.query)
    return [types.TextContent(type="text", text=json.dumps({"results": [r["answer"] for r in results]}))]
