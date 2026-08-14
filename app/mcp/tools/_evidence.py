from app.agents.context import ExecutionContext
from app.node_client import verify_records


async def filter_to_verified_records(ctx: ExecutionContext, matches: list[dict]) -> list[dict]:
    """Drops any Pinecone match whose recordId doesn't correspond to a
    live, fully-processed Mongo record. This runs unconditionally inside
    the tool implementation itself — not as a separate LLM-invokable step
    an agent could choose to skip — closing the gap where Pinecone's
    metadata-filtered deletes can lag behind a fresh upsert/delete."""
    record_ids = {m["metadata"]["recordId"] for m in matches if m.get("metadata", {}).get("recordId")}
    if not record_ids:
        return []
    valid = await verify_records(ctx, list(record_ids))
    return [m for m in matches if m.get("metadata", {}).get("recordId") in valid]
