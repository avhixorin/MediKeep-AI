from mcp.client.session import ClientSession
from mcp.types import Tool as McpTool


class ToolCallError(Exception):
    pass


class ToolRegistry:
    """Wraps one shared MCP ClientSession, narrowed to a specific agent's
    allowlist. `.call()` raises if asked for a tool outside that allowlist
    — a second, independent authorization layer alongside the MCP tool
    schemas themselves never exposing patientId/doctorId as arguments."""

    def __init__(self, session: ClientSession, allowed: tuple[str, ...], all_tool_defs: list[McpTool]):
        self._session = session
        self._allowed = set(allowed)
        self._all_tool_defs = all_tool_defs

    @classmethod
    async def create(cls, session: ClientSession, *, allowed: tuple[str, ...]) -> "ToolRegistry":
        listed = await session.list_tools()
        return cls(session, allowed, listed.tools)

    def narrowed_to(self, allowed: tuple[str, ...]) -> "ToolRegistry":
        """Builds a further-restricted registry over the same session and
        already-fetched tool definitions — no extra list_tools() round
        trip. Used by the orchestrator to hand each sub-agent only its own
        allowlisted tools."""
        return ToolRegistry(self._session, allowed, self._all_tool_defs)

    def schemas(self) -> list[McpTool]:
        return [t for t in self._all_tool_defs if t.name in self._allowed]

    async def call(self, name: str, arguments: dict) -> str:
        if name not in self._allowed:
            raise ToolCallError(f"Tool '{name}' is not permitted for this agent")

        result = await self._session.call_tool(name, arguments)
        text = result.content[0].text if result.content else ""
        if result.isError:
            raise ToolCallError(text or f"Tool '{name}' failed")
        return text
