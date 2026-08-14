from abc import ABC, abstractmethod

from mcp.types import Tool as McpTool

from app.providers.chat_types import ChatCompletion, ChatMessage
from app.providers.prompts import (
    build_classification_prompt,
    build_extraction_prompt,
    parse_classification,
    parse_extraction_json,
)
from app.schemas.document import DocumentType


class LLMProvider(ABC):
    """Text-generation capability: classification + structured extraction
    built on a single provider-specific `_complete`, plus real
    function-calling chat for the agentic RAG loop via `chat()`."""

    @abstractmethod
    async def _complete(self, prompt: str) -> str: ...

    @abstractmethod
    async def chat(self, messages: list[ChatMessage], tools: list[McpTool] | None = None) -> ChatCompletion: ...

    async def classify(self, text: str) -> DocumentType:
        raw = await self._complete(build_classification_prompt(text))
        return parse_classification(raw)

    async def extract(self, text: str, document_type: DocumentType) -> dict:
        raw = await self._complete(build_extraction_prompt(text, document_type))
        return parse_extraction_json(raw, document_type)

    async def transcribe_image(self, image_bytes: bytes, mime_type: str) -> str:
        """Vision-based transcription for scanned/photographed documents —
        far more reliable than tesseract OCR for real-world documents
        (skewed photos, watermarks, multi-column layouts). Providers
        without vision support can leave this unimplemented; the parsing
        pipeline falls back to tesseract when it raises."""
        raise NotImplementedError


class EmbeddingProvider(ABC):
    """Kept separate from LLMProvider on purpose: the LLM used for
    chat/classification/extraction is swappable per deployment preference,
    but the embedding model is pinned to whatever dimensionality the
    Pinecone index was created with (768, Gemini embedding-001) — mixing
    the two would silently break retrieval."""

    @abstractmethod
    async def embed(self, texts: list[str]) -> list[list[float]]: ...
