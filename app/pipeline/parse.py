import logging
from pathlib import Path

import pdfplumber
import pytesseract
from pdf2image import convert_from_path
from PIL import Image

from app.providers.factory import get_llm_provider

logger = logging.getLogger(__name__)

MIN_USABLE_TEXT_CHARS = 20


class ParseError(Exception):
    pass


def _extract_pdf_text(path: Path) -> str:
    try:
        with pdfplumber.open(path) as pdf:
            return "\n\n".join(page.extract_text() or "" for page in pdf.pages).strip()
    except Exception as exc:
        raise ParseError(f"Could not read document contents: {exc}") from exc


async def _transcribe_image_bytes(image_bytes: bytes, mime_type: str) -> str:
    """Vision-based transcription — the primary path for scanned/
    photographed documents. Far more reliable than tesseract for
    real-world documents (skewed photos, watermarks, multi-column
    layouts): tesseract on a photographed report can silently jumble or
    drop entire sections (e.g. merging two findings into one nonsensical
    line), which then feeds a plausible-but-wrong answer downstream even
    though nothing was technically "fabricated" from the LLM's point of
    view. Falls back to tesseract if the provider doesn't support vision
    or the call fails, so a missing/misconfigured vision provider still
    degrades to a working (if lower-quality) pipeline rather than failing
    the whole job."""
    try:
        text = await get_llm_provider().transcribe_image(image_bytes, mime_type)
        if text:
            return text
    except NotImplementedError:
        logger.info("Vision transcription not implemented for the configured LLM provider, using tesseract")
    except Exception as exc:
        logger.warning("Vision transcription failed, falling back to tesseract: %s", exc)
    return ""


async def _ocr_pdf(path: Path) -> str:
    """OCR fallback for scanned PDFs with no extractable text layer."""
    try:
        pages = convert_from_path(str(path))
    except Exception as exc:
        logger.warning("Could not rasterize PDF pages for OCR fallback for %s: %s", path, exc)
        return ""

    transcripts = []
    for page in pages:
        buffer = _image_to_jpeg_bytes(page)
        text = await _transcribe_image_bytes(buffer, "image/jpeg")
        if not text:
            try:
                text = pytesseract.image_to_string(page)
            except Exception as exc:
                logger.warning("Tesseract OCR unavailable/failed for %s: %s", path, exc)
                text = ""
        transcripts.append(text)
    return "\n\n".join(transcripts).strip()


def _image_to_jpeg_bytes(image: Image.Image) -> bytes:
    import io

    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG")
    return buf.getvalue()


async def _ocr_image(path: Path, mime_type: str) -> str:
    image_bytes = path.read_bytes()
    text = await _transcribe_image_bytes(image_bytes, mime_type)
    if text:
        return text
    try:
        return pytesseract.image_to_string(Image.open(path)).strip()
    except Exception as exc:
        logger.warning("Tesseract OCR unavailable/failed for %s: %s", path, exc)
        return ""


async def extract_text(path: Path, file_type: str) -> str:
    if file_type == "application/pdf":
        text = _extract_pdf_text(path)
        if len(text) < MIN_USABLE_TEXT_CHARS:
            ocr_text = await _ocr_pdf(path)
            if ocr_text:
                return ocr_text
        return text

    if file_type in ("image/png", "image/jpeg"):
        return await _ocr_image(path, file_type)

    raise ParseError(f"Unsupported file type: {file_type}")
