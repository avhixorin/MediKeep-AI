import asyncio
import uuid

import google.generativeai as genai
from mcp.types import Tool as McpTool

from app.config import get_settings
from app.providers.base import EmbeddingProvider, LLMProvider
from app.providers.chat_types import ChatCompletion, ChatMessage, ToolCall
from app.providers.tool_schema_adapter import mcp_tools_to_gemini

_EMBEDDING_MODEL = "models/gemini-embedding-001"
# gemini-flash-latest currently resolves to gemini-3.6-flash, whose free-tier
# daily quota (20 req/day/project) was exhausted during testing; flash-lite
# is a separate quota bucket and comfortably capable for this workload.
_CHAT_MODEL = "gemini-flash-lite-latest"
# The existing Pinecone index "medikeep" was created with dimension=768;
# gemini-embedding-001 defaults to 3072 dims but supports requesting a
# smaller output size explicitly. This must stay 768 unless the index is
# deliberately recreated with a different dimensionality.
_EMBEDDING_OUTPUT_DIMENSIONALITY = 768


def _configure() -> None:
    settings = get_settings()
    genai.configure(api_key=settings.gemini_api_key)


class GeminiLLMProvider(LLMProvider):
    def __init__(self) -> None:
        _configure()
        self._model = genai.GenerativeModel(_CHAT_MODEL)

    async def _complete(self, prompt: str) -> str:
        response = await self._model.generate_content_async(prompt)
        return response.text or ""

    async def transcribe_image(self, image_bytes: bytes, mime_type: str) -> str:
        response = await self._model.generate_content_async(
            [
                {"mime_type": mime_type, "data": image_bytes},
                "Transcribe all text in this medical document image exactly and completely, "
                "preserving structure and section headers. Output only the transcription, "
                "no commentary.",
            ]
        )
        return (response.text or "").strip()

    def _to_contents(self, messages: list[ChatMessage]) -> list:
        contents = []
        for m in messages:
            if m.role == "user":
                contents.append({"role": "user", "parts": [{"text": m.content}]})
            elif m.role == "assistant":
                if m.provider_data is not None:
                    # Echo the exact prior model turn verbatim — required
                    # for multi-turn function calling (carries the
                    # thought_signature Gemini expects back unmodified).
                    contents.append(m.provider_data)
                else:
                    contents.append({"role": "model", "parts": [{"text": m.content}]})
            elif m.role == "tool":
                contents.append(
                    {
                        "role": "user",
                        "parts": [{"function_response": {"name": m.tool_name, "response": {"result": m.content}}}],
                    }
                )
        return contents

    async def chat(self, messages: list[ChatMessage], tools: list[McpTool] | None = None) -> ChatCompletion:
        contents = self._to_contents(messages)
        model = genai.GenerativeModel(_CHAT_MODEL, tools=[mcp_tools_to_gemini(tools)]) if tools else self._model

        response = await model.generate_content_async(contents)
        candidate = response.candidates[0]
        parts = candidate.content.parts

        function_call_part = next((p for p in parts if p.function_call and p.function_call.name), None)
        if function_call_part:
            return ChatCompletion(
                text=None,
                tool_call=ToolCall(
                    id=str(uuid.uuid4()),
                    name=function_call_part.function_call.name,
                    arguments=dict(function_call_part.function_call.args),
                ),
                finish_reason="tool_call",
                provider_data=candidate.content,
            )

        text = "".join(p.text for p in parts if p.text)
        return ChatCompletion(text=text, tool_call=None, finish_reason="stop", provider_data=candidate.content)


class GeminiEmbeddingProvider(EmbeddingProvider):
    def __init__(self) -> None:
        _configure()

    async def embed(self, texts: list[str]) -> list[list[float]]:
        # Same throttle pattern the existing Node code used for Gemini
        # embedding calls, to stay within rate limits.
        vectors: list[list[float]] = []
        for text in texts:
            result = await genai.embed_content_async(
                model=_EMBEDDING_MODEL,
                content=text[:20000],
                task_type="retrieval_document",
                output_dimensionality=_EMBEDDING_OUTPUT_DIMENSIONALITY,
            )
            vectors.append(result["embedding"])
            await asyncio.sleep(0.1)
        return vectors
