import json

from app.agents.loop import ToolCallRecord

_CITATION_KEYS = ("recordId", "fileName", "documentType", "documentDate")


def extract_citations(tool_calls: list[ToolCallRecord]) -> list[dict]:
    """Pulls distinct record citations out of whatever tool results the
    agent loop actually touched — never invented, only what the tools
    genuinely returned."""
    seen: dict[str, dict] = {}

    for call in tool_calls:
        try:
            payload = json.loads(call.result_text)
        except (json.JSONDecodeError, TypeError):
            continue

        candidates: list[dict] = []
        if isinstance(payload, dict):
            if "recordId" in payload:
                candidates.append(payload)
            for value in payload.values():
                if isinstance(value, list):
                    candidates.extend(item for item in value if isinstance(item, dict) and "recordId" in item)

        for candidate in candidates:
            record_id = candidate.get("recordId")
            if not record_id or record_id in seen:
                continue
            seen[record_id] = {k: candidate.get(k) for k in _CITATION_KEYS if candidate.get(k) is not None}

    return list(seen.values())
