from fastapi import Header, HTTPException

from app.core.service_jwt import ServiceAuthError, verify_node_chat_token, verify_node_token
from app.schemas.claims import NodeChatClaims, NodeRequestClaims


async def verified_node_claims(authorization: str | None = Header(default=None)) -> NodeRequestClaims:
    """FastAPI dependency: every route except /health requires this.
    Rejects with 401 on any missing/invalid/expired/wrong-issuer token —
    there is no fallback to trusting a bare userId/patientId header."""
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing service authentication token")

    token = authorization.removeprefix("Bearer ").strip()
    try:
        return verify_node_token(token)
    except ServiceAuthError as exc:
        raise HTTPException(status_code=401, detail=f"Invalid service authentication token: {exc}") from exc


async def verified_node_chat_claims(authorization: str | None = Header(default=None)) -> NodeChatClaims:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing service authentication token")

    token = authorization.removeprefix("Bearer ").strip()
    try:
        return verify_node_chat_token(token)
    except ServiceAuthError as exc:
        raise HTTPException(status_code=401, detail=f"Invalid service authentication token: {exc}") from exc
