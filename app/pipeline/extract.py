import logging

from app.providers.factory import get_llm_provider
from app.schemas.document import DocumentType

logger = logging.getLogger(__name__)


async def extract_structured_data(text: str, document_type: DocumentType) -> dict:
    """Soft-fail policy, same reasoning as classify_document: an
    extraction hiccup should not fail the whole ingestion job. Fabrication
    is prevented at the prompt/schema level (see providers/prompts.py),
    not by treating failure as fatal."""
    if not text.strip():
        return {}
    try:
        return await get_llm_provider().extract(text, document_type)
    except Exception as exc:
        logger.warning("Extraction failed, defaulting to empty structuredData: %s", exc)
        return {}
