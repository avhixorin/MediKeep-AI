from dataclasses import dataclass


@dataclass(frozen=True)
class ExecutionContext:
    """The single trusted-context object for one chat request. Built
    exactly once, straight from verified JWT claims Node handed Python —
    never mutated, never reconstructed from LLM/tool-call arguments. Every
    tool handler and every Pinecone query is bound to this object; nothing
    downstream is allowed to widen or override it."""

    request_id: str
    conversation_id: str
    connection_id: str
    doctor_id: str
    patient_id: str
    requesting_user_id: str
    requesting_user_role: str
