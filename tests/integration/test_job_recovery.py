import asyncio
from datetime import UTC, datetime, timedelta
from uuid import uuid4

from sqlalchemy.ext.asyncio import async_sessionmaker

from app.core.pipeline import job_queue
from app.core.pipeline.job_queue import JobQueue
from app.models import Document, Job, Tenant, User, UserRole
from app.services.pipeline_service import PipelineService


async def test_expired_claim_recovers_and_cancelled_work_does_not_publish(engine, monkeypatch):
    factory = async_sessionmaker(engine, expire_on_commit=False)
    queue = JobQueue()
    queue._db_factory = factory
    suffix = uuid4().hex
    async with factory.begin() as db:
        tenant = Tenant(name="Worker", slug=f"worker-{suffix}")
        db.add(tenant)
        await db.flush()
        user = User(
            tenant_id=tenant.id,
            email=f"{suffix}@example.com",
            role=UserRole.ADMIN,
            full_name="Worker",
            hashed_password="unused",
        )
        document = Document(
            tenant_id=tenant.id,
            title="Document",
            filename="document.txt",
            mime_type="text/plain",
            file_size=1,
            storage_key="job_fixture",
            checksum="0" * 64,
        )
        db.add_all([user, document])
        await db.flush()
        job = Job(
            tenant_id=tenant.id,
            user_id=user.id,
            document_id=document.id,
            document_version=1,
            job_type="document_processing",
            status="processing",
            claim_id=uuid4(),
            lease_until=datetime.now(UTC) - timedelta(seconds=1),
        )
        db.add(job)
    claim = await queue._claim_next()
    assert claim is not None
    assert claim.job_id == job.id
    assert claim.claim_id != job.claim_id
    assert claim.retry_count == 1

    started = asyncio.Event()
    interrupted = asyncio.Event()

    async def process(self, document_id, tenant_id, version, progress):
        await progress("extract")
        started.set()
        try:
            await asyncio.Future()
        finally:
            interrupted.set()

    monkeypatch.setattr(job_queue, "POLL_INTERVAL_SECONDS", 0.02)
    monkeypatch.setattr(job_queue.PipelineExecutor, "process_document", process)
    task = asyncio.create_task(queue._run(claim))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        async with factory() as db:
            assert await PipelineService(db).cancel_job(job.id, user.id, tenant.id)
        await asyncio.wait_for(task, timeout=5)
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    assert interrupted.is_set()
    async with factory() as db:
        state = await db.get(Job, job.id)
        assert state.status == "cancelled"
        assert state.result_data is None
    assert await queue._claim_next() is None


async def test_job_retry_and_shared_pipeline_publish_chunks(engine, monkeypatch, tmp_path):
    from unittest.mock import AsyncMock

    from sqlalchemy import select

    from app.core.storage.local import LocalStorage
    from app.models.document_chunk import DocumentChunk

    storage = LocalStorage(str(tmp_path))
    monkeypatch.setattr("app.core.processing.pipeline.get_storage", lambda: storage)
    monkeypatch.setattr(job_queue.settings, "pipeline_base_delay_seconds", 0)
    embedder = AsyncMock()
    embedder.embed_batch.side_effect = [RuntimeError("provider unavailable"), [[0.1, 0.2]]]
    qdrant = AsyncMock()
    monkeypatch.setattr("app.services.embedding_service.EmbeddingService", lambda: embedder)
    monkeypatch.setattr("app.services.embedding_service.QdrantService", lambda: qdrant)

    factory = async_sessionmaker(engine, expire_on_commit=False)
    queue = JobQueue()
    queue._db_factory = factory
    suffix = uuid4().hex
    contents = b"This document is ready for text extraction and indexing."
    async with factory.begin() as db:
        tenant = Tenant(name="Indexing", slug=f"indexing-{suffix}")
        db.add(tenant)
        await db.flush()
        user = User(
            tenant_id=tenant.id,
            email=f"{suffix}@example.com",
            role=UserRole.EDITOR,
            full_name="Editor",
            hashed_password="unused",
        )
        document = Document(
            tenant_id=tenant.id,
            title="Document",
            filename="document.txt",
            mime_type="text/plain",
            file_size=len(contents),
            storage_key=f"{suffix}.txt",
            checksum="0" * 64,
        )
        db.add_all([user, document])
    await storage.save(document.storage_key, contents)

    async with factory() as db:
        job = await PipelineService(db).start_processing(document.id, user.id, tenant.id)
    first_claim = await queue._claim_next()
    assert first_claim is not None
    await queue._run(first_claim)
    async with factory() as db:
        state = await db.get(Job, job.id)
        assert state.status == "retrying"
        assert (
            await db.scalar(
                select(DocumentChunk.id).where(DocumentChunk.document_id == document.id)
            )
            is None
        )

    second_claim = await queue._claim_next()
    assert second_claim is not None
    assert second_claim.retry_count == 1
    await queue._run(second_claim)
    async with factory() as db:
        state = await db.get(Job, job.id)
        assert state.status == "completed"
        chunk = await db.scalar(
            select(DocumentChunk).where(DocumentChunk.document_id == document.id)
        )
        assert chunk.content == contents.decode()
        point = qdrant.upsert_chunks.await_args.args[0][0]
        assert point["id"] == str(chunk.id)
        assert point["payload"]["tenant_id"] == str(tenant.id)
        assert point["payload"]["version"] == document.current_version
