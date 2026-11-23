"""Index PostgreSQL chunks for the current document version."""

import logging
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.embeddings import EmbeddingService
from app.core.pipeline.retry import PermanentError
from app.core.processing.pipeline import ProcessingPipeline, Progress, lock_active_document
from app.core.vector_store import QdrantService
from app.models.document import Document
from app.models.document_chunk import DocumentChunk

logger = logging.getLogger(__name__)


class ChunkEmbeddingService:
    def __init__(self, db: AsyncSession):
        self.db = db

    async def embed_document_chunks(self, document_id: UUID, tenant_id: UUID) -> dict:
        return await self._run(document_id, tenant_id, extract=False)

    async def embed_and_process(self, document_id: UUID, tenant_id: UUID) -> dict:
        return await self._run(document_id, tenant_id, extract=True)

    async def _run(self, document_id: UUID, tenant_id: UUID, *, extract: bool) -> dict:
        try:
            document = await lock_active_document(self.db, document_id, tenant_id)
            if document is None:
                raise PermanentError("Document not found")
            if extract:
                result = await self.process_and_index(document)
            else:
                result = await self.index_chunks(document)
            await self.db.commit()
        except PermanentError as exc:
            await self.db.rollback()
            return {"success": False, "error": str(exc)}
        except Exception:
            await self.db.rollback()
            logger.exception("Failed to index document %s", document_id)
            return {"success": False, "error": "Document indexing failed"}
        return result

    async def process_and_index(self, document: Document, progress: Progress | None = None) -> dict:
        process_result = await ProcessingPipeline(self.db).extract_chunks(document, progress)
        embed_result = await self.index_chunks(document, progress)
        return {
            **process_result,
            **embed_result,
            "pipeline": "extract → chunk → embed → store",
        }

    async def index_chunks(self, document: Document, progress: Progress | None = None) -> dict:
        await self.db.flush()
        chunks = (
            await self.db.scalars(
                select(DocumentChunk)
                .where(
                    DocumentChunk.document_id == document.id,
                    DocumentChunk.tenant_id == document.tenant_id,
                    DocumentChunk.version == document.current_version,
                )
                .order_by(DocumentChunk.chunk_index)
            )
        ).all()
        if not chunks:
            raise PermanentError("No chunks found. Process the document first.")

        if progress is not None:
            await progress("embed")
        embedder = EmbeddingService()
        try:
            vectors = await embedder.embed_batch([chunk.content for chunk in chunks])
        finally:
            await embedder.client.close()

        points = [
            {
                "id": str(chunk.id),
                "vector": vector,
                "payload": {
                    "tenant_id": str(document.tenant_id),
                    "document_id": str(document.id),
                    "chunk_id": str(chunk.id),
                    "chunk_index": chunk.chunk_index,
                    "content": chunk.content,
                    "page_number": chunk.page_number,
                    "section_heading": chunk.section_heading,
                    "document_title": document.title,
                    "version": chunk.version,
                    "token_count": chunk.token_count,
                    "canonical_chunk": True,
                },
            }
            for chunk, vector in zip(chunks, vectors, strict=True)
            if vector
        ]
        if points:
            if progress is not None:
                await progress("index")
            qdrant = QdrantService()
            try:
                await qdrant.upsert_chunks(points)
            finally:
                await qdrant.client.close()
        return {
            "success": True,
            "document_id": str(document.id),
            "chunks_embedded": len(points),
            "total_chunks": len(chunks),
            "skipped": len(chunks) - len(points),
        }
