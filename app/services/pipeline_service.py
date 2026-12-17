"""
Pipeline service — high-level API for document processing.

USAGE:
  service = PipelineService(db)
  job = await service.start_processing(document_id, user_id, tenant_id)
  # Returns immediately with job ID

  # Later:
  status = await service.get_job_status(job_id)
"""

import logging
from uuid import UUID

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.core.exceptions import NotFoundError
from app.models.document import Document
from app.models.jobs import Job

logger = logging.getLogger(__name__)


class PipelineService:
    """High-level pipeline orchestrator."""

    def __init__(self, db: AsyncSession):
        self.db = db

    async def start_processing(
        self,
        document_id: UUID,
        user_id: UUID,
        tenant_id: UUID,
    ) -> Job:
        """
        Start processing a document in the background.

        Creates a job record and enqueues it for processing.
        Returns immediately — the actual processing happens async.
        """
        existing_query = (
            select(Job)
            .join(Document, Document.id == Job.document_id)
            .where(
                Job.document_id == document_id,
                Job.tenant_id == tenant_id,
                Document.tenant_id == tenant_id,
                Document.is_active.is_(True),
                Job.document_version == Document.current_version,
                Job.status.in_(["queued", "processing", "retrying"]),
            )
            .order_by(Job.created_at)
            .limit(1)
        )
        existing = await self.db.scalar(existing_query)
        if existing is not None:
            return existing

        document = await self.db.scalar(
            select(Document)
            .where(
                Document.id == document_id,
                Document.tenant_id == tenant_id,
                Document.is_active.is_(True),
            )
            .with_for_update(of=Document)
        )
        if document is None:
            raise NotFoundError(resource="Document", identifier=str(document_id))

        # The document lock serializes requests creating jobs for this version.
        existing = await self.db.scalar(existing_query)
        if existing is not None:
            await self.db.commit()
            return existing

        # Create new job
        job = Job(
            job_type="document_processing",
            document_id=document_id,
            document_version=document.current_version,
            user_id=user_id,
            tenant_id=tenant_id,
            status="queued",
            max_retries=get_settings().pipeline_max_retries,
        )
        self.db.add(job)
        await self.db.commit()
        await self.db.refresh(job)

        logger.info(f"Processing started for document {document_id}, job {job.id}")
        return job

    async def get_job_status(self, job_id: UUID, tenant_id: UUID) -> dict | None:
        """Get the current status of a job."""
        result = await self.db.execute(
            select(Job).where(Job.id == job_id, Job.tenant_id == tenant_id)
        )
        job = result.scalar_one_or_none()

        if not job:
            return None

        return {
            "id": str(job.id),
            "job_type": job.job_type,
            "status": job.status,
            "current_stage": job.current_stage,
            "progress_percent": round(job.progress_percent, 1),
            "stage_progress": round(job.stage_progress, 1),
            "retry_count": job.retry_count,
            "error_message": job.error_message,
            "result_data": job.result_data,
            "processing_time_ms": job.processing_time_ms,
            "created_at": job.created_at.isoformat() if job.created_at else None,
            "updated_at": job.updated_at.isoformat() if job.updated_at else None,
        }

    async def list_jobs(
        self,
        tenant_id: UUID,
        status: str | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> list[dict]:
        """List jobs for a tenant."""
        query = select(Job).where(Job.tenant_id == tenant_id)

        if status:
            query = query.where(Job.status == status)

        query = query.order_by(Job.created_at.desc()).limit(limit).offset(offset)

        result = await self.db.execute(query)
        jobs = result.scalars().all()

        return [
            {
                "id": str(j.id),
                "job_type": j.job_type,
                "document_id": str(j.document_id) if j.document_id else None,
                "status": j.status,
                "progress_percent": round(j.progress_percent, 1),
                "current_stage": j.current_stage,
                "processing_time_ms": j.processing_time_ms,
                "created_at": j.created_at.isoformat() if j.created_at else None,
            }
            for j in jobs
        ]

    async def cancel_job(self, job_id: UUID, user_id: UUID, tenant_id: UUID) -> bool:
        """Cancel a queued or processing job."""
        cancelled = await self.db.scalar(
            update(Job)
            .where(
                Job.id == job_id,
                Job.user_id == user_id,
                Job.tenant_id == tenant_id,
                Job.status.in_(("queued", "processing", "retrying")),
            )
            .values(status="cancelled", claim_id=None, lease_until=None, available_at=None)
            .returning(Job.id)
        )
        if cancelled is None:
            return False
        await self.db.commit()

        logger.info(f"Job {job_id} cancelled by user {user_id}")
        return True
