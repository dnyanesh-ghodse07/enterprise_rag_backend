"""
In-process job queue using asyncio.

WHY IN-PROCESS (not Celery):
For a single-server deployment, an in-process queue is simpler:
  ✅ No Redis dependency for the queue itself
  ✅ No separate worker process to manage
  ✅ Easier to debug (everything in one process)
  ✅ Good enough for 90% of use cases

WHEN TO UPGRADE TO CELERY:
  - Multiple server instances (horizontal scaling)
  - Need persistent queue (survives server restart)
  - Need scheduled tasks (cron-like)
  - Processing > 100 documents/hour

The PipelineService abstracts the queue, so switching
from asyncio.Queue to Celery requires changing only this file.
"""

import asyncio
import logging
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.core.pipeline.executor import PipelineExecutor
from app.core.pipeline.retry import PermanentError
from app.models.jobs import Job

settings = get_settings()
logger = logging.getLogger(__name__)


class JobQueue:
    """
    Async job queue for background processing.
    
    Runs as a background task within the FastAPI process.
    Processes jobs concurrently up to max_concurrent.
    """
    
    def __init__(self):
        self._queue: asyncio.Queue[UUID] = asyncio.Queue()
        self._running = False
        self._workers: list[asyncio.Task] = []
        self._semaphore = asyncio.Semaphore(
            settings.pipeline_max_concurrent_jobs
        )
    
    async def start(self, db_factory) -> None:
        """
        Start the job queue workers.
        
        Call this when the FastAPI app starts.
        """
        self._running = True
        self._db_factory = db_factory
        
        # Start worker tasks
        for i in range(settings.pipeline_max_concurrent_jobs):
            worker = asyncio.create_task(
                self._worker_loop(worker_id=i),
                name=f"job-worker-{i}",
            )
            self._workers.append(worker)
        
        logger.info(
            f"Job queue started with {settings.pipeline_max_concurrent_jobs} workers"
        )
    
    async def stop(self) -> None:
        """Stop the job queue gracefully."""
        self._running = False
        
        # Cancel workers
        for worker in self._workers:
            worker.cancel()
        
        await asyncio.gather(*self._workers, return_exceptions=True)
        logger.info("Job queue stopped")
    
    async def enqueue(self, job_id: UUID) -> None:
        """Add a job to the queue."""
        await self._queue.put(job_id)
        logger.info(f"Job {job_id} enqueued (queue size: {self._queue.qsize()})")
    
    async def _worker_loop(self, worker_id: int) -> None:
        """Main worker loop — picks up and processes jobs."""
        while self._running:
            try:
                # Wait for a job (with timeout to check _running flag)
                try:
                    job_id = await asyncio.wait_for(
                        self._queue.get(), timeout=5.0
                    )
                except asyncio.TimeoutError:
                    continue
                
                async with self._semaphore:
                    await self._process_job(job_id, worker_id)
            
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Worker {worker_id} error: {e}")
                await asyncio.sleep(1)  # Prevent tight error loops
    
    async def _process_job(self, job_id: UUID, worker_id: int) -> None:
        """Process a single job."""
        logger.info(f"Worker {worker_id}: Processing job {job_id}")
        
        async with self._db_factory() as db:
            # Load the job
            result = await db.execute(
                select(Job).where(Job.id == job_id)
            )
            job = result.scalar_one_or_none()
            
            if not job:
                logger.error(f"Job {job_id} not found")
                return
            
            if job.status not in ("queued", "retrying"):
                logger.warning(f"Job {job_id} status is '{job.status}', skipping")
                return
            
            # Execute the pipeline
            executor = PipelineExecutor(db)
            
            try:
                if job.job_type == "document_processing":
                    await executor.process_document(job)
                else:
                    logger.error(f"Unknown job type: {job.job_type}")
                    job.status = "failed"
                    job.error_message = f"Unknown job type: {job.job_type}"
                    await db.commit()
            
            except PermanentError as e:
                logger.error(f"Job {job_id} permanently failed: {e}")
                # Already marked as failed in executor
            
            except Exception as e:
                logger.error(f"Job {job_id} failed (will retry): {e}")
                # Re-enqueue if retries remaining
                if job.retry_count < job.max_retries:
                    delay = 2 ** job.retry_count  # Exponential backoff
                    await asyncio.sleep(delay)
                    await self.enqueue(job_id)


# Global job queue instance
job_queue = JobQueue()
