from app.pinecone_client import delete_by_record_id, upsert_chunks
from app.pipeline.chunk import Chunk
from app.schemas.claims import NodeRequestClaims
from app.schemas.document import DocumentType

MAX_METADATA_TEXT_CHARS = 4000


class StoreError(Exception):
    pass


async def store_chunks(
    *,
    claims: NodeRequestClaims,
    chunks: list[Chunk],
    embeddings: list[list[float]],
    document_type: DocumentType,
    document_date: str | None,
) -> None:
    """Idempotent: always deletes any existing vectors for this recordId
    before upserting, using deterministic IDs, so retries/reprocessing
    never duplicate or leave stale chunks behind."""
    try:
        delete_by_record_id(claims.recordId)

        vectors = [
            {
                "id": f"{claims.recordId}#{chunk.index}",
                "values": embedding,
                "metadata": {
                    "recordId": claims.recordId,
                    "patientId": claims.patientId,
                    "doctorId": claims.doctorId,
                    "connectionId": claims.connectionId,
                    "uploadedBy": claims.uploadedBy,
                    "uploadedByRole": claims.uploadedByRole,
                    "documentType": document_type.value,
                    "documentDate": document_date or "",
                    "chunkIndex": chunk.index,
                    "chunkText": chunk.text[:MAX_METADATA_TEXT_CHARS],
                    "fileName": claims.fileName,
                },
            }
            for chunk, embedding in zip(chunks, embeddings)
        ]

        upsert_chunks(vectors)
    except Exception as exc:
        raise StoreError(f"Could not store document vectors: {exc}") from exc
