from app.agents.base import AgentResult, AgentState, BaseAgent
from app.agents.context import ExecutionContext
from app.agents.loop import run_agent_loop
from app.agents.registry import register_agent
from app.agents.tools import ToolRegistry

_SYSTEM_PROMPT = """You answer questions about how to use the Medikeep platform (uploading records,
connecting with a doctor, what processing statuses mean, what Ask AI can do). Use
search_platform_knowledge to find the relevant information, then answer concisely and helpfully.

You must NEVER answer questions about a specific patient's medical data, diagnoses, or records —
you have no access to that here and must not guess. If the question is actually about medical
record content, say you can't help with that here and suggest asking about the records directly."""


@register_agent("platform")
class PlatformAgent(BaseAgent):
    name = "platform"
    allowed_tools = ("search_platform_knowledge",)

    async def run(self, ctx: ExecutionContext, tools: ToolRegistry, state: AgentState) -> AgentResult:
        result = await run_agent_loop(
            tools,
            system_prompt=_SYSTEM_PROMPT,
            user_message=state.message,
            trace=state.trace,
        )
        return AgentResult(answer=result.text, citations=[])
