from app.providers.chat_types import ChatMessage
from app.providers.factory import get_llm_provider

_REWRITE_PROMPT = """Rewrite the user's latest message as a standalone question that
doesn't depend on the conversation history — resolve pronouns and references like
"that", "it", "the previous one", "what about X" using the history below.

If the message is already standalone, return it unchanged.
Respond with ONLY the rewritten question, nothing else.

Conversation history (most recent last):
{history}

Latest message: {message}"""


def _render_history(history: list[dict], *, max_chars: int = 1500) -> str:
    if not history:
        return "(no prior messages)"

    lines = []
    for turn in history:
        prefix = "User" if turn.get("role") == "user" else "Assistant"
        citations = turn.get("citations") or []
        cite_hint = ""
        if citations:
            types_seen = ", ".join(sorted({c.get("documentType", "") for c in citations if c.get("documentType")}))
            if types_seen:
                cite_hint = f" [cites: {types_seen}]"
        lines.append(f"{prefix}: {turn.get('content', '')}{cite_hint}")

    rendered = "\n".join(lines)
    # Truncate from the oldest turns first — the most recent context
    # matters most for resolving a follow-up.
    while len(rendered) > max_chars and lines:
        lines.pop(0)
        rendered = "\n".join(lines)
    return rendered or "(no prior messages)"


async def rewrite_query(message: str, history: list[dict]) -> str:
    if not history:
        return message

    prompt = _REWRITE_PROMPT.format(history=_render_history(history), message=message)
    completion = await get_llm_provider().chat([ChatMessage(role="user", content=prompt)])
    rewritten = (completion.text or "").strip()
    return rewritten or message
