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

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.pipeline.job_queue import job_queue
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
        # Check for existing pending job for this document
        result = await self.db.execute(
            select(Job).where(
                Job.document_id == document_id,
                Job.status.in_(["queued", "processing", "retrying"]),
            )
        )
        existing = result.scalar_one_or_none()
        
        if existing:
            logger.warning(
                f"Document {document_id} already has a pending job: {existing.id}"
            )
            return existing
        
        # Create new job
        job = Job(
            job_type="document_processing",
            document_id=document_id,
            user_id=user_id,
            tenant_id=tenant_id,
            status="queued",
            max_retries=3,
        )
        self.db.add(job)
        await self.db.commit()
        await self.db.refresh(job)
        
        # Enqueue for background processing
        await job_queue.enqueue(job.id)
        
        logger.info(f"Processing started for document {document_id}, job {job.id}")
        return job
    
    async def get_job_status(self, job_id: UUID) -> dict | None:
        """Get the current status of a job."""
        result = await self.db.execute(
            select(Job).where(Job.id == job_id)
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
    
    async def cancel_job(self, job_id: UUID, user_id: UUID) -> bool:
        """Cancel a queued or processing job."""
        result = await self.db.execute(
            select(Job).where(
                Job.id == job_id,
                Job.user_id == user_id,
            )
        )
        job = result.scalar_one_or_none()
        
        if not job or job.status in ("completed", "failed", "cancelled"):
            return False
        
        job.status = "cancelled"
        await self.db.commit()
        
        logger.info(f"Job {job_id} cancelled by user {user_id}")
        return True
