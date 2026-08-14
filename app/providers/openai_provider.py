import json
import uuid

from mcp.types import Tool as McpTool
from openai import AsyncOpenAI

from app.config import get_settings
from app.providers.base import EmbeddingProvider, LLMProvider
from app.providers.chat_types import ChatCompletion, ChatMessage, ToolCall
from app.providers.tool_schema_adapter import mcp_tools_to_openai

_CHAT_MODEL = "gpt-4o-mini"
_EMBEDDING_MODEL = "text-embedding-3-small"


class OpenAILLMProvider(LLMProvider):
    def __init__(self) -> None:
        self._client = AsyncOpenAI(api_key=get_settings().openai_api_key)

    async def _complete(self, prompt: str) -> str:
        response = await self._client.chat.completions.create(
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        return response.choices[0].message.content or ""

    def _to_openai_messages(self, messages: list[ChatMessage]) -> list[dict]:
        out = []
        for m in messages:
            if m.role == "user":
                out.append({"role": "user", "content": m.content})
            elif m.role == "assistant":
                if m.tool_call:
                    out.append(
                        {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": m.tool_call.id,
                                    "type": "function",
                                    "function": {"name": m.tool_call.name, "arguments": json.dumps(m.tool_call.arguments)},
                                }
                            ],
                        }
                    )
                else:
                    out.append({"role": "assistant", "content": m.content})
            elif m.role == "tool":
                out.append({"role": "tool", "tool_call_id": m.tool_call_id, "content": m.content})
        return out

    async def chat(self, messages: list[ChatMessage], tools: list[McpTool] | None = None) -> ChatCompletion:
        response = await self._client.chat.completions.create(
            model=_CHAT_MODEL,
            messages=self._to_openai_messages(messages),
            tools=mcp_tools_to_openai(tools) if tools else None,
            temperature=0,
        )
        choice = response.choices[0]
        message = choice.message

        if message.tool_calls:
            call = message.tool_calls[0]
            return ChatCompletion(
                text=None,
                tool_call=ToolCall(id=call.id or str(uuid.uuid4()), name=call.function.name, arguments=json.loads(call.function.arguments)),
                finish_reason="tool_call",
            )

        return ChatCompletion(text=message.content or "", tool_call=None, finish_reason="stop")


class OpenAIEmbeddingProvider(EmbeddingProvider):
    def __init__(self) -> None:
        self._client = AsyncOpenAI(api_key=get_settings().openai_api_key)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        response = await self._client.embeddings.create(model=_EMBEDDING_MODEL, input=texts)
        return [item.embedding for item in response.data]
