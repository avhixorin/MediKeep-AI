import logging
import os

from app.pipeline.callback import send_callback
from app.pipeline.chunk import chunk_text
from app.pipeline.classify import classify_document
from app.pipeline.embed import EmbeddingError, embed_chunks
from app.pipeline.extract import extract_structured_data
from app.pipeline.fetch import FetchError, fetch_file
from app.pipeline.parse import ParseError, extract_text
from app.pipeline.store import StoreError, store_chunks
from app.schemas.claims import NodeRequestClaims

logger = logging.getLogger(__name__)


async def run_pipeline(claims: NodeRequestClaims) -> None:
    """Sequences the full document-processing pipeline for one record.
    Wrapped in a single top-level try/except so that no matter which step
    fails, exactly one callback is always sent to Node — a record must
    never be left stuck with no result reported at all."""
    file_path = None
    try:
        file_path = await fetch_file(claims.fileUrl, claims.fileName)

        text = await extract_text(file_path, claims.fileType)

        document_type = await classify_document(text)
        structured_data = await extract_structured_data(text, document_type)
        document_date = structured_data.get("date") if isinstance(structured_data, dict) else None

        chunks = chunk_text(text)
        embeddings = await embed_chunks(chunks)
        await store_chunks(
            claims=claims,
            chunks=chunks,
            embeddings=embeddings,
            document_type=document_type,
            document_date=document_date,
        )

        await send_callback(
            claims,
            status="COMPLETED",
            body={
                "documentType": document_type.value,
                "documentDate": document_date,
                "structuredData": structured_data,
                "chunkCount": len(chunks),
            },
        )
    except (FetchError, ParseError, EmbeddingError, StoreError) as exc:
        logger.error("Processing failed for record %s: %s", claims.recordId, exc)
        await send_callback(claims, status="FAILED", body={"error": str(exc)})
    except Exception as exc:  # pragma: no cover - unexpected/defensive
        logger.exception("Unexpected error processing record %s", claims.recordId)
        await send_callback(claims, status="FAILED", body={"error": "Unexpected processing error"})
    finally:
        if file_path is not None:
            try:
                os.unlink(file_path)
            except OSError:
                pass
