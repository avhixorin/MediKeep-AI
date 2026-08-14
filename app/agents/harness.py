import json
import logging

from app.agents.base import AgentState
from app.agents.context import ExecutionContext
from app.agents.tools import ToolRegistry
from app.agents.tracing import ProgressEmitter, Trace
from app.mcp.session import open_tool_session
from app.mcp.tools import ALL_TOOLS

logger = logging.getLogger(__name__)


async def handle_chat_request(
    ctx: ExecutionContext,
    *,
    history: list[dict],
    message: str,
    emit_progress: ProgressEmitter,
) -> dict:
    """Opens the MCP session, builds the Trace, runs the OrchestratorAgent,
    logs the trace, and always returns an answer — a chat request must
    never leave the client hanging on an unhandled exception."""
    # Deferred import: orchestrator_agent imports sub-agents which import
    # this harness's types, so importing it at module load time would
    # create a cycle. Importing here, inside the function, breaks it.
    from app.agents.orchestrator_agent import OrchestratorAgent

    trace = Trace(ctx, emit_progress)
    orchestrator = OrchestratorAgent()
    state = AgentState(message=message, history=history, trace=trace)

    try:
        async with open_tool_session(ctx) as session:
            # The orchestrator gets the full tool set (it's trusted Python
            # dispatch code, not an LLM tool-calling loop) so it can hand
            # each sub-agent its own narrower registry via .narrowed_to().
            root_tools = await ToolRegistry.create(session, allowed=tuple(ALL_TOOLS.keys()))
            result = await orchestrator.run(ctx, root_tools, state)
        answer, citations = result.answer, result.citations
    except Exception:
        logger.exception("Chat request failed for conversation %s", ctx.conversation_id)
        answer = "Something went wrong while processing your question. Please try again."
        citations = []

    # Logged as one JSON line (not via `extra=`, which the default
    # formatter silently drops) — requestId here matches the requestId
    # Node logged at dispatch, so one id greps across both services' logs.
    logger.info("ai_chat_trace %s", json.dumps(trace.to_log_record()))
    return {"answer": answer, "citations": citations}
