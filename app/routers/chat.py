import asyncio
import json
import logging

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from app.agents.context import ExecutionContext
from app.agents.harness import handle_chat_request
from app.dependencies.auth import verified_node_chat_claims
from app.schemas.claims import ChatRequest, NodeChatClaims

logger = logging.getLogger(__name__)

router = APIRouter()


def _sse_event(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@router.post("/ai/chat")
async def chat(payload: ChatRequest, claims: NodeChatClaims = Depends(verified_node_chat_claims)):
    """Streams real-time progress events as the agent harness actually
    executes each stage, followed by exactly one final event. The
    ExecutionContext below is built solely from the verified JWT claims —
    never from the request body, which carries only message/history."""
    ctx = ExecutionContext(
        request_id=claims.requestId,
        conversation_id=claims.conversationId,
        connection_id=claims.connectionId,
        doctor_id=claims.doctorId,
        patient_id=claims.patientId,
        requesting_user_id=claims.requestingUserId,
        requesting_user_role=claims.requestingUserRole,
    )

    queue: asyncio.Queue = asyncio.Queue()

    async def emit_progress(event: dict) -> None:
        await queue.put(("progress", event))

    async def run() -> None:
        try:
            result = await handle_chat_request(
                ctx,
                history=[m.model_dump() for m in payload.history],
                message=payload.message,
                emit_progress=emit_progress,
            )
            await queue.put(("final", result))
        except Exception:
            logger.exception("Unhandled error in chat request %s", ctx.request_id)
            await queue.put(("error", {"message": "Internal error, please try again.", "code": "INTERNAL_ERROR"}))
        finally:
            await queue.put(None)

    async def event_stream():
        task = asyncio.create_task(run())
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                event_type, data = item
                yield _sse_event(event_type, data)
        finally:
            if not task.done():
                task.cancel()

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
