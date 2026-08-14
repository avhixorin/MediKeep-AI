from dataclasses import dataclass
from typing import Any


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class ChatMessage:
    role: str  # "user" | "assistant" | "tool"
    content: str = ""
    tool_call: ToolCall | None = None  # set when role="assistant" and the model wants to call a tool
    tool_call_id: str | None = None  # set when role="tool" — which call this result answers
    tool_name: str | None = None  # set when role="tool"
    # Opaque, provider-native representation of this turn (e.g. Gemini's
    # Content proto, which carries a thought_signature some models require
    # to be echoed back verbatim for multi-turn function calling to work).
    # Only meaningful within one in-memory agent loop — never persisted.
    provider_data: Any = None


@dataclass
class ChatCompletion:
    text: str | None
    tool_call: ToolCall | None
    finish_reason: str  # "stop" | "tool_call" | "length"
    provider_data: Any = None
