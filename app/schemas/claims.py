from pydantic import BaseModel


class NodeRequestClaims(BaseModel):
    """Verified claims from a Node-issued service JWT. Everything the
    pipeline knows about who/what it's processing comes from here — never
    re-derived or looked up independently, since Node is the sole source of
    authorization truth."""

    recordId: str
    patientId: str
    doctorId: str
    connectionId: str
    uploadedBy: str
    uploadedByRole: str
    fileUrl: str
    fileType: str
    fileName: str
    callbackUrl: str


class CallbackPayload(BaseModel):
    documentType: str | None = None
    documentDate: str | None = None
    structuredData: dict | None = None
    chunkCount: int = 0
    error: str | None = None


class NodeChatClaims(BaseModel):
    """Verified claims from a Node-issued chat-kickoff service JWT. This
    is the trusted context ExecutionContext is built from — never from
    the request body."""

    requestId: str
    conversationId: str
    connectionId: str
    doctorId: str
    patientId: str
    requestingUserId: str
    requestingUserRole: str


class ChatMessageIn(BaseModel):
    role: str
    content: str
    citations: list[dict] | None = None


class ChatRequest(BaseModel):
    message: str
    history: list[ChatMessageIn] = []
