import uuid

from anthropic import AsyncAnthropic
from mcp.types import Tool as McpTool

from app.config import get_settings
from app.providers.base import LLMProvider
from app.providers.chat_types import ChatCompletion, ChatMessage, ToolCall
from app.providers.tool_schema_adapter import mcp_tools_to_anthropic

_CHAT_MODEL = "claude-sonnet-5"


class AnthropicLLMProvider(LLMProvider):
    def __init__(self) -> None:
        self._client = AsyncAnthropic(api_key=get_settings().anthropic_api_key)

    async def _complete(self, prompt: str) -> str:
        response = await self._client.messages.create(
            model=_CHAT_MODEL,
            max_tokens=2048,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(block.text for block in response.content if block.type == "text")

    def _to_anthropic_messages(self, messages: list[ChatMessage]) -> list[dict]:
        out = []
        for m in messages:
            if m.role == "user":
                out.append({"role": "user", "content": m.content})
            elif m.role == "assistant":
                if m.tool_call:
                    out.append(
                        {
                            "role": "assistant",
                            "content": [
                                {"type": "tool_use", "id": m.tool_call.id, "name": m.tool_call.name, "input": m.tool_call.arguments}
                            ],
                        }
                    )
                else:
                    out.append({"role": "assistant", "content": m.content})
            elif m.role == "tool":
                out.append(
                    {
                        "role": "user",
                        "content": [{"type": "tool_result", "tool_use_id": m.tool_call_id, "content": m.content}],
                    }
                )
        return out

    async def chat(self, messages: list[ChatMessage], tools: list[McpTool] | None = None) -> ChatCompletion:
        response = await self._client.messages.create(
            model=_CHAT_MODEL,
            max_tokens=2048,
            messages=self._to_anthropic_messages(messages),
            tools=mcp_tools_to_anthropic(tools) if tools else [],
        )

        tool_use_block = next((b for b in response.content if b.type == "tool_use"), None)
        if tool_use_block:
            return ChatCompletion(
                text=None,
                tool_call=ToolCall(id=tool_use_block.id or str(uuid.uuid4()), name=tool_use_block.name, arguments=dict(tool_use_block.input)),
                finish_reason="tool_call",
            )

        text = "".join(b.text for b in response.content if b.type == "text")
        return ChatCompletion(text=text, tool_call=None, finish_reason="stop")
