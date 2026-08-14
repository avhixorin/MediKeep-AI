from dataclasses import dataclass
from typing import Awaitable, Callable

import mcp.types as types

from app.agents.context import ExecutionContext
from app.mcp.tools import (
    get_connected_doctors,
    get_connected_patients,
    get_document_chunks,
    get_record,
    get_record_metadata,
    search_platform_knowledge,
    search_records,
)


@dataclass(frozen=True)
class ToolModule:
    name: str
    schema: types.Tool
    run: Callable[[dict, ExecutionContext], Awaitable[list[types.TextContent]]]


ALL_TOOLS: dict[str, ToolModule] = {
    module.NAME: ToolModule(name=module.NAME, schema=module.SCHEMA, run=module.run)
    for module in (
        search_records,
        get_record,
        get_record_metadata,
        get_document_chunks,
        get_connected_doctors,
        get_connected_patients,
        search_platform_knowledge,
    )
}
