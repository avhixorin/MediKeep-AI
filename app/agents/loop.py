import logging
from dataclasses import dataclass, field

from app.agents.tools import ToolCallError, ToolRegistry
from app.agents.tracing import Trace
from app.providers.chat_types import ChatMessage
from app.providers.factory import get_llm_provider

logger = logging.getLogger(__name__)

MAX_ITERATIONS = 6

# Maps tool name -> a redacted, user-safe progress label. Any tool not
# listed here (there shouldn't be any) falls back to a generic label —
# never the tool name/arguments themselves, which could hint at internal
# mechanics.
TOOL_PROGRESS_LABELS = {
    "search_records": "searching_records",
    "get_record": "reading_documents",
    "get_record_metadata": "reading_documents",
    "get_document_chunks": "reading_documents",
    "get_connected_doctors": "looking_up_connections",
    "get_connected_patients": "looking_up_connections",
    "search_platform_knowledge": "consulting_platform_knowledge",
}


@dataclass
class ToolCallRecord:
    name: str
    arguments: dict
    result_text: str


@dataclass
class AgentLoopResult:
    text: str
    tool_calls: list[ToolCallRecord] = field(default_factory=list)


async def run_agent_loop(
    tools: ToolRegistry,
    *,
    system_prompt: str,
    user_message: str,
    trace: Trace | None = None,
) -> AgentLoopResult:
    """Bounded ReAct loop: the LLM decides the tool-call sequence itself
    via real function-calling against `tools`'s allowlisted schemas — not
    a hardcoded plan. This is what makes a multi-step question like
    "compare my latest two blood reports" genuinely agentic."""
    llm = get_llm_provider()
    messages: list[ChatMessage] = [ChatMessage(role="user", content=f"{system_prompt}\n\n{user_message}")]
    tool_log: list[ToolCallRecord] = []
    schemas = tools.schemas()

    for iteration in range(MAX_ITERATIONS):
        completion = await llm.chat(messages, tools=schemas if schemas else None)

        if completion.tool_call is None:
            return AgentLoopResult(text=completion.text or "", tool_calls=tool_log)

        call = completion.tool_call
        messages.append(ChatMessage(role="assistant", tool_call=call, provider_data=completion.provider_data))

        label = TOOL_PROGRESS_LABELS.get(call.name, "using_a_tool")
        try:
            if trace is not None:
                async with trace.span(f"tool.{call.name}", progress_label=label, tool=call.name, iteration=iteration) as span:
                    result_text = await tools.call(call.name, call.arguments)
                    span.attributes["resultLength"] = len(result_text)
            else:
                result_text = await tools.call(call.name, call.arguments)
        except ToolCallError as exc:
            result_text = f"Error: {exc}"
            logger.warning("Tool call %s failed: %s", call.name, exc)

        tool_log.append(ToolCallRecord(name=call.name, arguments=call.arguments, result_text=result_text))
        messages.append(ChatMessage(role="tool", content=result_text, tool_call_id=call.id, tool_name=call.name))

    logger.warning("Agent loop hit MAX_ITERATIONS=%d without a final answer", MAX_ITERATIONS)
    return AgentLoopResult(
        text="I wasn't able to fully answer that within the allotted steps. Could you rephrase or narrow the question?",
        tool_calls=tool_log,
    )
