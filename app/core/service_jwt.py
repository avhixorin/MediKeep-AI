import uuid
from datetime import datetime, timedelta, timezone

import jwt

from app.config import get_settings
from app.schemas.claims import NodeChatClaims, NodeRequestClaims

REQUIRED_CLAIMS = {
    "recordId",
    "patientId",
    "doctorId",
    "connectionId",
    "uploadedBy",
    "uploadedByRole",
    "fileUrl",
    "fileType",
    "fileName",
    "callbackUrl",
}

REQUIRED_CHAT_CLAIMS = {
    "requestId",
    "conversationId",
    "connectionId",
    "doctorId",
    "patientId",
    "requestingUserId",
    "requestingUserRole",
}


class ServiceAuthError(Exception):
    pass


def verify_node_token(token: str) -> NodeRequestClaims:
    """Verifies a service JWT issued by the Node backend: signature,
    issuer, audience, expiry, and presence of every required claim. Raises
    ServiceAuthError on any failure — callers must treat that as 401."""
    settings = get_settings()
    try:
        decoded = jwt.decode(
            token,
            settings.service_jwt_secret,
            algorithms=["HS256"],
            issuer=settings.service_jwt_issuer_node,
            audience=settings.service_jwt_audience_ai,
        )
    except jwt.PyJWTError as exc:
        raise ServiceAuthError(str(exc)) from exc

    missing = REQUIRED_CLAIMS - decoded.keys()
    if missing:
        raise ServiceAuthError(f"Missing required claims: {sorted(missing)}")

    return NodeRequestClaims(**{k: decoded[k] for k in REQUIRED_CLAIMS})


def verify_node_chat_token(token: str) -> NodeChatClaims:
    """Verifies the service JWT Node mints for a chat kickoff — same
    signature/issuer/audience/expiry checks as verify_node_token, narrowed
    to the chat-context claims shape. This is the sole source of the
    ExecutionContext used for the rest of the request."""
    settings = get_settings()
    try:
        decoded = jwt.decode(
            token,
            settings.service_jwt_secret,
            algorithms=["HS256"],
            issuer=settings.service_jwt_issuer_node,
            audience=settings.service_jwt_audience_ai,
        )
    except jwt.PyJWTError as exc:
        raise ServiceAuthError(str(exc)) from exc

    missing = REQUIRED_CHAT_CLAIMS - decoded.keys()
    if missing:
        raise ServiceAuthError(f"Missing required claims: {sorted(missing)}")

    return NodeChatClaims(**{k: decoded[k] for k in REQUIRED_CHAT_CLAIMS})


def mint_context_token(
    *, connection_id: str, doctor_id: str, patient_id: str, requesting_user_id: str, requesting_user_role: str
) -> str:
    """Mints a fresh service JWT for Python's mid-chat calls back into
    Node (roster lookups, evidence verification). Carries forward exactly
    the trusted context Node originally handed Python for this chat
    request — never a broader or re-derived context — so Node can
    independently re-verify it against the live DB."""
    settings = get_settings()
    now = datetime.now(timezone.utc)
    payload = {
        "iss": settings.service_jwt_issuer_self,
        "aud": settings.service_jwt_audience_node,
        "sub": connection_id,
        "connectionId": connection_id,
        "doctorId": doctor_id,
        "patientId": patient_id,
        "requestingUserId": requesting_user_id,
        "requestingUserRole": requesting_user_role,
        "iat": now,
        "exp": now + timedelta(seconds=settings.service_jwt_expiry_seconds),
        "jti": str(uuid.uuid4()),
    }
    return jwt.encode(payload, settings.service_jwt_secret, algorithm="HS256")


def mint_callback_token(*, record_id: str, patient_id: str, doctor_id: str, connection_id: str, status: str) -> str:
    """Mints a fresh, short-lived service JWT for the Python -> Node
    callback. Minted at completion time rather than reusing the (much
    older) inbound kickoff token, since processing may run long."""
    settings = get_settings()
    now = datetime.now(timezone.utc)
    payload = {
        "iss": settings.service_jwt_issuer_self,
        "aud": settings.service_jwt_audience_node,
        "sub": record_id,
        "recordId": record_id,
        "patientId": patient_id,
        "doctorId": doctor_id,
        "connectionId": connection_id,
        "status": status,
        "iat": now,
        "exp": now + timedelta(seconds=settings.service_jwt_expiry_seconds),
        "jti": str(uuid.uuid4()),
    }
    return jwt.encode(payload, settings.service_jwt_secret, algorithm="HS256")
