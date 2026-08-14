import asyncio
import logging
from typing import Awaitable, Callable, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")


async def with_retry(fn: Callable[[], Awaitable[T]], *, retries: int = 2, timeout_s: float = 20.0) -> T:
    """Uniform retry+timeout wrapper for LLM calls and tool calls. Raises
    the last error after exhausting attempts — callers decide how to
    degrade (soft-fail vs. propagate) at their own level."""
    last_error: BaseException | None = None
    for attempt in range(retries + 1):
        try:
            return await asyncio.wait_for(fn(), timeout=timeout_s)
        except Exception as exc:  # noqa: BLE001 - intentionally broad, retried uniformly
            last_error = exc
            logger.warning("Attempt %d/%d failed: %s", attempt + 1, retries + 1, exc)
    assert last_error is not None
    raise last_error
