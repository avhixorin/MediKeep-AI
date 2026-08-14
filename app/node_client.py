import logging

import httpx

from app.agents.context import ExecutionContext
from app.config import get_settings
from app.core.service_jwt import mint_context_token

logger = logging.getLogger(__name__)


class NodeClientError(Exception):
    pass


def _context_auth_headers(ctx: ExecutionContext) -> dict[str, str]:
    token = mint_context_token(
        connection_id=ctx.connection_id,
        doctor_id=ctx.doctor_id,
        patient_id=ctx.patient_id,
        requesting_user_id=ctx.requesting_user_id,
        requesting_user_role=ctx.requesting_user_role,
    )
    return {"Authorization": f"Bearer {token}"}


async def get_connection_roster(ctx: ExecutionContext, role: str) -> list[dict]:
    """role is 'doctors' or 'patients'. Never called with any identity
    value other than what's already bound in ctx."""
    settings = get_settings()
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            response = await client.get(
                f"{settings.node_internal_base_url}/connections/roster",
                params={"role": role},
                headers=_context_auth_headers(ctx),
            )
            response.raise_for_status()
    except httpx.HTTPError as exc:
        logger.warning("get_connection_roster failed for connection %s: %s", ctx.connection_id, exc)
        raise NodeClientError(str(exc)) from exc

    return response.json()["data"]["entries"]


async def get_record(ctx: ExecutionContext, record_id: str) -> dict | None:
    """Fetches one record's metadata/structuredData, scoped to ctx's own
    connection — Node 404s if the record belongs to a different
    connection, so this can never be used to read across connections."""
    settings = get_settings()
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            response = await client.get(
                f"{settings.node_internal_base_url}/records/{record_id}",
                headers=_context_auth_headers(ctx),
            )
            if response.status_code == 404:
                return None
            response.raise_for_status()
    except httpx.HTTPError as exc:
        logger.warning("get_record failed for record %s: %s", record_id, exc)
        raise NodeClientError(str(exc)) from exc

    return response.json()["data"]


async def verify_records(ctx: ExecutionContext, record_ids: list[str]) -> set[str]:
    """Returns the subset of record_ids that are still live, fully-processed
    records on ctx's connection. Anything not in the returned set must be
    treated as if it doesn't exist — never trust Pinecone alone for
    existence (metadata-filtered deletes can lag behind a fresh upsert)."""
    if not record_ids:
        return set()

    settings = get_settings()
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            response = await client.post(
                f"{settings.node_internal_base_url}/records/verify",
                json={"recordIds": record_ids, "connectionId": ctx.connection_id},
                headers=_context_auth_headers(ctx),
            )
            response.raise_for_status()
    except httpx.HTTPError as exc:
        logger.warning("verify_records failed for connection %s: %s", ctx.connection_id, exc)
        # Fail closed: if Node can't be reached to confirm evidence is
        # still valid, treat nothing as verified rather than risk showing
        # stale/deleted content.
        return set()

    return set(response.json()["data"]["valid"])
