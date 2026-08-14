import logging

from fastapi import FastAPI

from app.config import get_settings
from app.routers import chat, health, process

logging.basicConfig(level=logging.INFO)

app = FastAPI(title="Medikeep AI Service", description="Internal AI intelligence service. Not reachable by frontends.")


@app.on_event("startup")
async def on_startup() -> None:
    # Fail fast on missing/invalid configuration rather than surfacing
    # confusing errors on the first real request.
    get_settings()


app.include_router(health.router)
app.include_router(process.router)
app.include_router(chat.router)
