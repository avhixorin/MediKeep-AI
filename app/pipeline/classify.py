import logging

from app.providers.factory import get_llm_provider
from app.schemas.document import DocumentType

logger = logging.getLogger(__name__)


async def classify_document(text: str) -> DocumentType:
    """Soft-fail policy: an LLM error here should not lose an otherwise
    searchable document, so classification failures degrade to OTHER
    rather than failing the whole ingestion job."""
    if not text.strip():
        return DocumentType.OTHER
    try:
        return await get_llm_provider().classify(text)
    except Exception as exc:
        logger.warning("Classification failed, defaulting to OTHER: %s", exc)
        return DocumentType.OTHER
