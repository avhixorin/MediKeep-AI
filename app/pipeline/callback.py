import asyncio
import logging

import httpx

from app.core.service_jwt import mint_callback_token
from app.schemas.claims import NodeRequestClaims

logger = logging.getLogger(__name__)

RETRY_DELAYS_SECONDS = [1, 3, 8]


async def send_callback(claims: NodeRequestClaims, status: str, body: dict) -> None:
    """Reports the processing result back to Node. Retried with backoff —
    if Node is unreachable for all attempts, the record is left in
    whatever state Node already has it in (PROCESSING); Node's own
    processing-timeout sweep is what recovers that case, not this retry
    loop."""
    token = mint_callback_token(
        record_id=claims.recordId,
        patient_id=claims.patientId,
        doctor_id=claims.doctorId,
        connection_id=claims.connectionId,
        status=status,
    )
    headers = {"Authorization": f"Bearer {token}"}

    last_error: Exception | None = None
    for attempt, delay in enumerate([0, *RETRY_DELAYS_SECONDS]):
        if delay:
            await asyncio.sleep(delay)
        try:
            async with httpx.AsyncClient(timeout=10) as client:
                response = await client.post(claims.callbackUrl, json=body, headers=headers)
                response.raise_for_status()
            return
        except httpx.HTTPError as exc:
            last_error = exc
            logger.warning("Callback attempt %d failed for record %s: %s", attempt + 1, claims.recordId, exc)

    logger.error("All callback attempts failed for record %s: %s", claims.recordId, last_error)
