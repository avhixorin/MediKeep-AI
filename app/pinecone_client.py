from functools import lru_cache

from pinecone import Pinecone

from app.agents.context import ExecutionContext
from app.config import get_settings


@lru_cache
def get_index():
    settings = get_settings()
    pc = Pinecone(api_key=settings.pinecone_api_key)
    return pc.Index(settings.pinecone_index_name)


def build_scoped_filter(ctx: ExecutionContext, **extra) -> dict:
    """The one place a Pinecone metadata filter gets built for chat/RAG
    queries. doctorId, patientId, AND connectionId are all included
    (redundant on purpose) — ctx is fixed to a single connection for the
    entire request, so a doctor connected to multiple patients can never
    have another patient's ID enter a filter here."""
    return {
        "doctorId": {"$eq": ctx.doctor_id},
        "patientId": {"$eq": ctx.patient_id},
        "connectionId": {"$eq": ctx.connection_id},
        **extra,
    }


def scoped_query(ctx: ExecutionContext, vector: list[float], *, top_k: int, extra_filter: dict | None = None) -> list[dict]:
    """The only sanctioned Pinecone query entrypoint for chat/RAG tools —
    no tool file should call get_index().query() directly. Enforces the
    authorization filter unconditionally."""
    result = get_index().query(
        vector=vector,
        filter=build_scoped_filter(ctx, **(extra_filter or {})),
        top_k=top_k,
        include_metadata=True,
    )
    return result.get("matches", [])


def delete_by_record_id(record_id: str) -> None:
    """Deletes every chunk vector for a record via metadata filter — a
    record maps to many chunk vectors, not one. Always called before a
    (re)upsert so reprocessing never duplicates or leaves stale chunks."""
    index = get_index()
    try:
        index.delete(filter={"recordId": {"$eq": record_id}})
    except Exception as exc:  # pragma: no cover - defensive: a fresh record
        # with no prior vectors raises on some Pinecone plans/index types;
        # that's not a real failure for our purposes.
        if "Namespace not found" not in str(exc):
            raise


def upsert_chunks(vectors: list[dict]) -> None:
    if not vectors:
        return
    index = get_index()
    index.upsert(vectors=vectors)
