"""Claim and run durable document jobs stored in PostgreSQL."""

import asyncio
import logging
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from time import monotonic
from uuid import UUID, uuid4

from sqlalchemy import func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import get_settings
from app.core.pipeline.executor import PipelineExecutor
from app.core.pipeline.retry import PermanentError
from app.core.pipeline.stages import STAGE_PROGRESS
from app.models.jobs import Job

logger = logging.getLogger(__name__)
settings = get_settings()
POLL_INTERVAL_SECONDS = 1


@dataclass(frozen=True)
class Claim:
    job_id: UUID
    claim_id: UUID
    document_id: UUID | None
    tenant_id: UUID
    document_version: int | None
    job_type: str
    retry_count: int
    max_retries: int


class JobQueue:
    def __init__(self) -> None:
        self._workers: list[asyncio.Task[None]] = []
        self._db_factory: async_sessionmaker[AsyncSession]

    async def start(self, db_factory: async_sessionmaker[AsyncSession]) -> None:
        self._db_factory = db_factory
        self._workers = [
            asyncio.create_task(self._worker_loop(), name=f"job-worker-{worker}")
            for worker in range(settings.pipeline_max_concurrent_jobs)
        ]

    async def stop(self) -> None:
        for worker in self._workers:
            worker.cancel()
        await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers.clear()

    async def _worker_loop(self) -> None:
        while True:
            try:
                claim = await self._claim_next()
                if claim is not None:
                    await self._run(claim)
                    continue
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Document worker failed")
            await asyncio.sleep(POLL_INTERVAL_SECONDS)

    async def _claim_next(self) -> Claim | None:
        now = datetime.now(UTC)
        async with self._db_factory.begin() as db:
            job = await db.scalar(
                select(Job)
                .where(
                    or_(
                        Job.status.in_(("queued", "retrying"))
                        & or_(Job.available_at.is_(None), Job.available_at <= now),
                        (Job.status == "processing")
                        & or_(Job.lease_until.is_(None), Job.lease_until <= now),
                    )
                )
                .order_by(Job.created_at)
                .limit(1)
                .with_for_update(skip_locked=True)
            )
            if job is None:
                return None

            if job.status == "processing":
                if job.retry_count >= job.max_retries:
                    job.status = "failed"
                    job.error_message = "Processing stopped before the job could finish"
                    job.claim_id = None
                    job.lease_until = None
                    return None
                job.retry_count += 1

            claim_id = uuid4()
            job.status = "processing"
            job.claim_id = claim_id
            job.lease_until = now + timedelta(seconds=settings.pipeline_job_timeout_seconds + 30)
            job.available_at = None
            job.current_stage = "validate"
            job.progress_percent = 0
            job.stage_progress = 0
            job.error_message = None
            return Claim(
                job.id,
                claim_id,
                job.document_id,
                job.tenant_id,
                job.document_version,
                job.job_type,
                job.retry_count,
                job.max_retries,
            )

    async def _run(self, claim: Claim) -> None:
        work = asyncio.create_task(self._execute(claim))
        watcher = asyncio.create_task(self._watch_claim(claim))
        try:
            done, _ = await asyncio.wait({work, watcher}, return_when=asyncio.FIRST_COMPLETED)
            if work in done:
                await work
            else:
                await watcher
        except asyncio.CancelledError:
            work.cancel()
            await asyncio.gather(work, return_exceptions=True)
            try:
                async with asyncio.timeout(5):
                    await self._release(claim, status="queued")
            except Exception:
                logger.exception("Could not release job %s during shutdown", claim.job_id)
            raise
        except PermanentError as exc:
            await self._release(claim, status="failed", error_message=str(exc))
        except Exception:
            logger.exception("Processing attempt failed for job %s", claim.job_id)
            if claim.retry_count < claim.max_retries:
                delay = min(
                    settings.pipeline_max_delay_seconds,
                    settings.pipeline_base_delay_seconds * 2**claim.retry_count,
                )
                await self._release(
                    claim,
                    status="retrying",
                    retry_count=claim.retry_count + 1,
                    available_at=datetime.now(UTC) + timedelta(seconds=delay),
                    error_message="Processing attempt failed",
                )
            else:
                await self._release(
                    claim, status="failed", error_message="Document processing failed"
                )
        finally:
            work.cancel()
            watcher.cancel()
            await asyncio.gather(work, watcher, return_exceptions=True)

    async def _watch_claim(self, claim: Claim) -> None:
        while True:
            await asyncio.sleep(POLL_INTERVAL_SECONDS)
            async with self._db_factory() as db:
                active = await db.scalar(select(Job.id).where(*self._active_claim(claim)))
            if active is None:
                return

    async def _execute(self, claim: Claim) -> None:
        if (
            claim.job_type != "document_processing"
            or claim.document_id is None
            or claim.document_version is None
        ):
            raise PermanentError("Document version is no longer available.")

        async def progress(stage: str) -> None:
            async with self._db_factory.begin() as db:
                await db.execute(
                    update(Job)
                    .where(*self._active_claim(claim))
                    .values(
                        current_stage=stage,
                        progress_percent=STAGE_PROGRESS[stage],
                    )
                )

        start = monotonic()
        async with self._db_factory() as db:
            async with asyncio.timeout(settings.pipeline_job_timeout_seconds):
                result = await PipelineExecutor(db).process_document(
                    claim.document_id, claim.tenant_id, claim.document_version, progress
                )
            # Publish chunks and job completion together, provided this claim still owns the job.
            completed = await db.scalar(
                update(Job)
                .where(*self._active_claim(claim))
                .values(
                    status="completed",
                    current_stage="done",
                    stage_progress=100,
                    progress_percent=100,
                    processing_time_ms=(monotonic() - start) * 1000,
                    result_data=result,
                    claim_id=None,
                    lease_until=None,
                )
                .returning(Job.id)
            )
            if completed is not None:
                await db.commit()

    async def _release(self, claim: Claim, *, status: str, **values) -> None:
        async with self._db_factory.begin() as db:
            await db.execute(
                update(Job)
                .where(*self._active_claim(claim))
                .values(status=status, claim_id=None, lease_until=None, **values)
            )

    @staticmethod
    def _active_claim(claim: Claim) -> tuple:
        return (
            Job.id == claim.job_id,
            Job.claim_id == claim.claim_id,
            Job.status == "processing",
            Job.lease_until > func.statement_timestamp(),
        )
