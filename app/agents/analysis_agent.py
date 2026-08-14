from app.agents.base import AgentResult, AgentState, BaseAgent
from app.agents.context import ExecutionContext
from app.agents.registry import register_agent
from app.agents.tools import ToolRegistry
from app.providers.chat_types import ChatMessage
from app.providers.factory import get_llm_provider

_SYSTEM_PROMPT = """You are writing the final answer to a patient's or doctor's question about their
medical records, using ONLY the evidence provided below — never outside knowledge, never
assumptions.

CRITICAL RULES:
- Only state values, dates, diagnoses, medications, or doctor information that literally appear
  in the evidence. Never fabricate or infer anything not present.
- If the evidence is insufficient to answer the question, say plainly: "The available records do
  not contain enough information to answer this." Do not guess or pad the answer.
- Where relevant, mention which record/document type/date a fact came from.
- You are not a doctor. Do not diagnose or prescribe. For anything resembling medical advice,
  clearly frame it as information from the records and suggest the person consult their doctor.
- Be concise and direct — no chain-of-thought, no meta-commentary about your process.

Evidence gathered:
---
{evidence}
---

Question: {question}"""

_INSUFFICIENT_EVIDENCE_MARKER = "do not contain enough information"


def _citations_actually_used(answer: str, citations: list[dict]) -> list[dict]:
    """RagAgent may gather evidence from several searches, not all of
    which end up relevant to the final answer (e.g. it tried a few query
    variants before concluding there's no matching record at all) —
    surface only citations the answer actually draws on, so a grounded
    "not enough information" response doesn't carry a stray citation."""
    if _INSUFFICIENT_EVIDENCE_MARKER in answer.lower():
        return []

    answer_lower = answer.lower()
    return [c for c in citations if (c.get("fileName") or c.get("recordId", "")).lower() in answer_lower]


@register_agent("analysis")
class AnalysisAgent(BaseAgent):
    name = "analysis"
    allowed_tools = ()

    async def run(self, ctx: ExecutionContext, tools: ToolRegistry, state: AgentState) -> AgentResult:
        evidence = state.working.get("evidence", "")
        question = state.working.get("rewritten_query", state.message)
        citations = state.working.get("citations", [])

        prompt = _SYSTEM_PROMPT.format(evidence=evidence or "(no evidence found)", question=question)
        completion = await get_llm_provider().chat([ChatMessage(role="user", content=prompt)])
        answer = (completion.text or "").strip()

        return AgentResult(answer=answer, citations=_citations_actually_used(answer, citations))
