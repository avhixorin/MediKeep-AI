from app.pipeline.chunk import Chunk
from app.providers.factory import get_embedding_provider


class EmbeddingError(Exception):
    pass


async def embed_chunks(chunks: list[Chunk]) -> list[list[float]]:
    """Hard-failure step: unlike classify/extract, a failure here means
    the document cannot be made searchable at all, so it must fail the
    whole job (FAILED) rather than degrade silently."""
    if not chunks:
        return []
    try:
        return await get_embedding_provider().embed([c.text for c in chunks])
    except Exception as exc:
        raise EmbeddingError(f"Could not generate embeddings: {exc}") from exc
