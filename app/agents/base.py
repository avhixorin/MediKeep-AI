from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar

from app.agents.context import ExecutionContext
from app.agents.tools import ToolRegistry
from app.agents.tracing import Trace


@dataclass
class AgentState:
    """Working state for one chat turn, threaded through the orchestrator
    and whichever sub-agents it dispatches to."""

    message: str
    history: list[dict] = field(default_factory=list)
    trace: Trace | None = None
    # Scratch space for cross-agent handoff within one request (e.g. the
    # rewritten query, classified intent, partial results from a prior
    # sub-agent in a multi-step plan) — never authorization data, which
    # only ever lives on ExecutionContext.
    working: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentResult:
    answer: str
    citations: list[dict] = field(default_factory=list)


class BaseAgent(ABC):
    name: ClassVar[str]
    # Allowlist, not a convention — ToolRegistry enforces this at the
    # client layer regardless of what the MCP server itself exposes.
    allowed_tools: ClassVar[tuple[str, ...]] = ()

    @abstractmethod
    async def run(self, ctx: ExecutionContext, tools: ToolRegistry, state: AgentState) -> AgentResult: ...
