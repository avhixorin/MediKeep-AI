from fastapi import APIRouter

from app.config import get_settings

router = APIRouter()


@router.get("/health")
async def health():
    """Unauthenticated — used by Node to check liveness before/around
    kickoff calls. Only checks config presence, not live external calls."""
    try:
        settings = get_settings()
        configured = bool(settings.pinecone_api_key and settings.service_jwt_secret)
    except Exception:
        configured = False

    return {"status": "ok" if configured else "misconfigured"}
