"""Converts MCP JSON-Schema tool definitions into each provider's native
function-calling format, once — tool authors never write provider-specific
schemas."""

from mcp.types import Tool as McpTool

_JSON_TYPE_TO_GEMINI = {
    "string": "STRING",
    "integer": "INTEGER",
    "number": "NUMBER",
    "boolean": "BOOLEAN",
    "object": "OBJECT",
    "array": "ARRAY",
}


def _json_schema_to_gemini(schema: dict) -> "genai.protos.Schema":  # noqa: F821
    import google.generativeai as genai

    schema_type = _JSON_TYPE_TO_GEMINI.get(schema.get("type", "string"), "STRING")
    kwargs: dict = {"type": getattr(genai.protos.Type, schema_type)}
    if "description" in schema:
        kwargs["description"] = schema["description"]
    if "enum" in schema:
        kwargs["enum"] = schema["enum"]
    if schema_type == "OBJECT":
        properties = schema.get("properties", {})
        kwargs["properties"] = {k: _json_schema_to_gemini(v) for k, v in properties.items()}
        if schema.get("required"):
            kwargs["required"] = schema["required"]
    if schema_type == "ARRAY" and "items" in schema:
        kwargs["items"] = _json_schema_to_gemini(schema["items"])
    return genai.protos.Schema(**kwargs)


def mcp_tools_to_gemini(tools: list[McpTool]) -> "genai.protos.Tool":  # noqa: F821
    import google.generativeai as genai

    declarations = [
        genai.protos.FunctionDeclaration(
            name=tool.name,
            description=tool.description or "",
            parameters=_json_schema_to_gemini(tool.inputSchema),
        )
        for tool in tools
    ]
    return genai.protos.Tool(function_declarations=declarations)


def mcp_tools_to_openai(tools: list[McpTool]) -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description or "",
                "parameters": tool.inputSchema,
            },
        }
        for tool in tools
    ]


def mcp_tools_to_anthropic(tools: list[McpTool]) -> list[dict]:
    return [
        {
            "name": tool.name,
            "description": tool.description or "",
            "input_schema": tool.inputSchema,
        }
        for tool in tools
    ]
