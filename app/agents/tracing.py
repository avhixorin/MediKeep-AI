import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, AsyncGenerator, Awaitable, Callable

from app.agents.context import ExecutionContext

ProgressEmitter = Callable[[dict], Awaitable[None]]


@dataclass
class Span:
    span_id: str
    name: str
    started_at: float
    ended_at: float | None = None
    status: str = "ok"
    # Detailed, internal-only — goes to the structured log (never the browser).
    attributes: dict[str, Any] = field(default_factory=dict)
    # Redacted, safe for the end user — goes to the SSE progress stream.
    progress_label: str | None = None

    @property
    def duration_ms(self) -> float | None:
        if self.ended_at is None:
            return None
        return round((self.ended_at - self.started_at) * 1000, 1)


class Trace:
    """One Trace per chat request, feeding both the structured
    observability log and the real-time SSE progress stream from the
    identical execution — spans fire their progress event the instant
    they actually open/close, never simulated or batched after the fact."""

    def __init__(self, ctx: ExecutionContext, emit_progress: ProgressEmitter | None = None):
        self.ctx = ctx
        self._emit_progress = emit_progress
        self.spans: list[Span] = []

    @asynccontextmanager
    async def span(self, name: str, *, progress_label: str | None = None, **attrs: Any) -> AsyncGenerator[Span, None]:
        span = Span(span_id=str(uuid.uuid4()), name=name, started_at=time.monotonic(), attributes=dict(attrs), progress_label=progress_label)
        self.spans.append(span)
        if progress_label and self._emit_progress:
            await self._emit_progress({"stage": progress_label, "detail": None})
        try:
            yield span
        except Exception:
            span.status = "error"
            raise
        finally:
            span.ended_at = time.monotonic()

    def to_log_record(self) -> dict:
        return {
            "requestId": self.ctx.request_id,
            "conversationId": self.ctx.conversation_id,
            "connectionId": self.ctx.connection_id,
            "doctorId": self.ctx.doctor_id,
            "patientId": self.ctx.patient_id,
            "requestingUserRole": self.ctx.requesting_user_role,
            "spans": [
                {"name": s.name, "durationMs": s.duration_ms, "status": s.status, **s.attributes} for s in self.spans
            ],
            "totalDurationMs": round(sum(s.duration_ms or 0 for s in self.spans), 1),
            "finalStatus": "error" if any(s.status == "error" for s in self.spans) else "ok",
        }
