from fastapi import APIRouter, BackgroundTasks, Depends

from app.dependencies.auth import verified_node_claims
from app.pipeline.orchestrator import run_pipeline
from app.schemas.claims import NodeRequestClaims

router = APIRouter()


@router.post("/process", status_code=202)
async def process_document(
    background_tasks: BackgroundTasks,
    claims: NodeRequestClaims = Depends(verified_node_claims),
):
    """Kicks off document processing in the background and acknowledges
    immediately — Node does not wait for the (potentially long) pipeline
    to finish; the result arrives later via the callback Node exposes."""
    background_tasks.add_task(run_pipeline, claims)
    return {"status": "accepted", "recordId": claims.recordId}
