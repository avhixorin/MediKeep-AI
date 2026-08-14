from app.agents.analysis_agent import AnalysisAgent
from app.agents.base import AgentResult, AgentState, BaseAgent
from app.agents.context import ExecutionContext
from app.agents.intent import Intent, classify_intent
from app.agents.platform_agent import PlatformAgent
from app.agents.query_rewrite import rewrite_query
from app.agents.rag_agent import RagAgent
from app.agents.registry import register_agent
from app.agents.tools import ToolCallError, ToolRegistry
from app.mcp.tools import ALL_TOOLS
from app.providers.chat_types import ChatMessage
from app.providers.factory import get_llm_provider


@register_agent("orchestrator")
class OrchestratorAgent(BaseAgent):
    """Determines what the user is asking, decides which agent(s) are
    needed, and dispatches — real routing based on intent classification,
    not a Question -> Pinecone -> LLM shortcut."""

    name = "orchestrator"
    # The orchestrator itself is trusted Python dispatch code (not an LLM
    # tool-calling loop), so it holds the full tool set and hands each
    # sub-agent its own narrower registry — the actual LLM-facing
    # restriction happens at the sub-agent level.
    allowed_tools = tuple(ALL_TOOLS.keys())

    async def run(self, ctx: ExecutionContext, tools: ToolRegistry, state: AgentState) -> AgentResult:
        trace = state.trace

        if trace is not None:
            async with trace.span("rewrite_query", progress_label="rewriting_query"):
                rewritten = await rewrite_query(state.message, state.history)
        else:
            rewritten = await rewrite_query(state.message, state.history)
        state.working["rewritten_query"] = rewritten

        if trace is not None:
            async with trace.span("classify_intent", progress_label="classifying_intent") as span:
                intent = await classify_intent(rewritten)
                span.attributes["intent"] = intent.value
        else:
            intent = await classify_intent(rewritten)

        if intent == Intent.PLATFORM_QUERY:
            platform_agent = PlatformAgent()
            return await platform_agent.run(ctx, tools.narrowed_to(platform_agent.allowed_tools), state)

        if intent in (Intent.PATIENT_QUERY, Intent.DOCTOR_QUERY):
            return await self._answer_identity_query(ctx, tools, state, intent)

        # RECORD_QUERY or COMPLEX: RagAgent gathers evidence, AnalysisAgent
        # synthesizes a strictly-grounded final answer from it. Two
        # distinct agents so the grounding contract lives in exactly one
        # place regardless of how the evidence was gathered.
        rag_agent = RagAgent()
        rag_result = await rag_agent.run(ctx, tools.narrowed_to(rag_agent.allowed_tools), state)
        state.working["evidence"] = rag_result.answer
        state.working["citations"] = rag_result.citations

        analysis_agent = AnalysisAgent()
        if trace is not None:
            async with trace.span("analysis", progress_label="generating_answer"):
                return await analysis_agent.run(ctx, tools.narrowed_to(analysis_agent.allowed_tools), state)
        return await analysis_agent.run(ctx, tools.narrowed_to(analysis_agent.allowed_tools), state)

    async def _answer_identity_query(
        self, ctx: ExecutionContext, tools: ToolRegistry, state: AgentState, intent: Intent
    ) -> AgentResult:
        tool_name = "get_connected_doctors" if intent == Intent.DOCTOR_QUERY else "get_connected_patients"
        trace = state.trace

        try:
            if trace is not None:
                async with trace.span(f"tool.{tool_name}", progress_label="looking_up_connections"):
                    result_text = await tools.call(tool_name, {})
            else:
                result_text = await tools.call(tool_name, {})
        except ToolCallError:
            return AgentResult(answer="I couldn't look that up right now. Please try again.", citations=[])

        prompt = (
            "Answer the user's question using ONLY this data — do not add or infer anything not "
            f"present:\n{result_text}\n\nQuestion: {state.working.get('rewritten_query', state.message)}"
        )
        completion = await get_llm_provider().chat([ChatMessage(role="user", content=prompt)])
        return AgentResult(answer=(completion.text or "").strip(), citations=[])
