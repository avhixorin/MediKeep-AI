from app.agents.base import AgentResult, AgentState, BaseAgent
from app.agents.citations import extract_citations
from app.agents.context import ExecutionContext
from app.agents.loop import run_agent_loop
from app.agents.registry import register_agent
from app.agents.tools import ToolRegistry

_SYSTEM_PROMPT = """You are gathering evidence to answer a medical-records question from the
authorized records available to you through your tools.

- Use search_records to find relevant chunks; use get_document_chunks or get_record to read a
  specific record's full content once you've identified it (e.g. for comparisons).
- Call as many tools as you need to gather sufficient evidence for the question, including
  multi-step questions (e.g. finding and reading two separate records to compare them).
- Once you have enough evidence, respond with a concise factual summary of what you found —
  concrete values, dates, and source records. Do not add medical advice or interpretation; that
  happens in a later step. If you found no relevant evidence after searching, say so plainly."""


@register_agent("rag")
class RagAgent(BaseAgent):
    name = "rag"
    allowed_tools = ("search_records", "get_record", "get_record_metadata", "get_document_chunks")

    async def run(self, ctx: ExecutionContext, tools: ToolRegistry, state: AgentState) -> AgentResult:
        result = await run_agent_loop(
            tools,
            system_prompt=_SYSTEM_PROMPT,
            user_message=state.working.get("rewritten_query", state.message),
            trace=state.trace,
        )
        return AgentResult(answer=result.text, citations=extract_citations(result.tool_calls))
