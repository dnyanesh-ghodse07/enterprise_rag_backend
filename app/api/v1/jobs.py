"""
Job management API endpoints.

ENDPOINTS:
  POST /api/v1/jobs/process/{document_id}  → Start processing
  GET  /api/v1/jobs/{job_id}                → Get job status
  GET  /api/v1/jobs                         → List jobs
  POST /api/v1/jobs/{job_id}/cancel         → Cancel a job
"""

from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import CurrentUser, EditorUser, limit_editor_work
from app.core.database import get_session
from app.core.exceptions import NotFoundError
from app.services.pipeline_service import PipelineService

router = APIRouter()


@router.post(
    "/process/{document_id}",
    dependencies=[Depends(limit_editor_work)],
    status_code=202,
    summary="Start document processing",
    description="Queue a document for background processing (extract → chunk → embed → index).",
)
async def start_processing(
    document_id: UUID,
    user: EditorUser,
    db: AsyncSession = Depends(get_session),
) -> dict:
    """Start processing a document. Returns immediately with job ID."""
    service = PipelineService(db)
    
    job = await service.start_processing(
        document_id=document_id,
        user_id=user.id,
        tenant_id=user.tenant_id,
    )
    
    return {
        "job_id": str(job.id),
        "status": job.status,
        "message": "Processing started. Check status at /api/v1/jobs/{job_id}",
    }


@router.get(
    "/{job_id}",
    summary="Get job status",
    description="Get the current status and progress of a job.",
)
async def get_job_status(
    job_id: UUID,
    user: CurrentUser,
    db: AsyncSession = Depends(get_session),
) -> dict:
    """Get detailed status of a processing job."""
    service = PipelineService(db)
    status = await service.get_job_status(job_id, user.tenant_id)
    
    if not status:
        raise NotFoundError("Job", job_id)
    
    return status


@router.get(
    "",
    summary="List jobs",
)
async def list_jobs(
    user: CurrentUser,
    status: str | None = None,
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    db: AsyncSession = Depends(get_session),
) -> list[dict]:
    """List processing jobs for the current tenant."""
    service = PipelineService(db)
    return await service.list_jobs(
        tenant_id=user.tenant_id,
        status=status,
        limit=limit,
        offset=offset,
    )


@router.post(
    "/{job_id}/cancel",
    summary="Cancel a job",
)
async def cancel_job(
    job_id: UUID,
    user: CurrentUser,
    db: AsyncSession = Depends(get_session),
) -> dict:
    """Cancel a queued or processing job."""
    service = PipelineService(db)
    success = await service.cancel_job(job_id, user.id, user.tenant_id)
    
    if not success:
        raise HTTPException(
            status_code=400,
            detail="Job cannot be cancelled (already completed, failed, or not found)",
        )
    
    return {"status": "cancelled", "job_id": str(job_id)}
