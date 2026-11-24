"""Run the shared ingestion pipeline for a claimed document version."""

from collections.abc import Awaitable, Callable
from uuid import UUID

from opentelemetry.trace import StatusCode
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.observability import ai_span
from app.core.pipeline.retry import PermanentError
from app.core.processing.pipeline import lock_active_document
from app.services.embedding_service import ChunkEmbeddingService


class PipelineExecutor:
    def __init__(self, db: AsyncSession):
        self.db = db

    async def process_document(
        self,
        document_id: UUID,
        tenant_id: UUID,
        version: int,
        progress: Callable[[str], Awaitable[None]],
    ) -> dict:
        with ai_span("cognix.document.ingest", "CHAIN") as span:
            await progress("validate")
            document = await lock_active_document(self.db, document_id, tenant_id)
            if document is None or document.current_version != version:
                raise PermanentError("Document version is no longer available.")
            result = await ChunkEmbeddingService(self.db).process_and_index(document, progress)
            span.set_attribute("cognix.ingestion.chunk_count", result["chunks_created"])
            span.set_status(StatusCode.OK)
        return {
            "validate": {"file_size": document.file_size, "mime_type": document.mime_type},
            "extract": {"text_length": result["total_characters"], "page_count": result["total_pages"]},
            "chunk": {"chunks_created": result["chunks_created"]},
            "embed": {"embeddings_generated": result["chunks_embedded"]},
            "index": {"vectors_indexed": result["chunks_embedded"]},
        }
