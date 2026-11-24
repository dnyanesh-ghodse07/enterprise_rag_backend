"""Extract and persist chunks for a locked, tenant-owned document."""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from uuid import UUID

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.core.pipeline.retry import PermanentError
from app.core.processing.chunker import ChunkingEngine
from app.core.processing.extractors import get_extractor
from app.core.storage import get_storage
from app.models.document import Document, DocumentStatus
from app.models.document_chunk import DocumentChunk

logger = logging.getLogger(__name__)
Progress = Callable[[str], Awaitable[None]]


async def lock_active_document(
    db: AsyncSession, document_id: UUID, tenant_id: UUID
) -> Document | None:
    return await db.scalar(
        select(Document)
        .where(
            Document.id == document_id,
            Document.tenant_id == tenant_id,
            Document.is_active.is_(True),
        )
        .with_for_update(of=Document)
        .execution_options(populate_existing=True)
    )


class ProcessingPipeline:
    def __init__(self, db: AsyncSession):
        self.db = db

    async def process(self, document_id: UUID, tenant_id: UUID) -> dict:
        document = await lock_active_document(self.db, document_id, tenant_id)
        if document is None:
            return {"success": False, "error": "Document not found"}

        try:
            result = await self.extract_chunks(document)
        except PermanentError as exc:
            document.status = DocumentStatus.ERROR
            await self.db.commit()
            return {"success": False, "error": str(exc)}
        except Exception:
            await self.db.rollback()
            logger.exception("Failed to process document %s", document_id)
            return {"success": False, "error": "Document processing failed"}

        await self.db.commit()
        return result

    async def extract_chunks(self, document: Document, progress: Progress | None = None) -> dict:
        """Replace the current chunks inside the caller's document-lock transaction."""
        if document.file_size > get_settings().max_extraction_size_mb * 1024 * 1024:
            raise PermanentError("Document exceeds the extraction size limit")
        extractor = get_extractor(document.mime_type)
        if extractor is None:
            raise PermanentError(f"No extractor available for {document.mime_type}")

        if progress is not None:
            await progress("extract")
        storage = get_storage()
        try:
            file_content = await storage.get(document.storage_key)
        except FileNotFoundError as exc:
            raise PermanentError(
                "The source file is missing from storage. Restore it or upload a new version."
            ) from exc
        extraction = await extractor.extract(file_content, document.filename)
        if not extraction.success:
            raise PermanentError(extraction.error or "Text extraction failed")
        if extraction.is_empty:
            raise PermanentError("No text content found in document")

        if progress is not None:
            await progress("chunk")
        chunks = await asyncio.to_thread(ChunkingEngine().chunk, extraction)
        if not chunks:
            raise PermanentError("Chunking produced no chunks")

        await self.db.execute(
            delete(DocumentChunk).where(
                DocumentChunk.document_id == document.id,
                DocumentChunk.tenant_id == document.tenant_id,
            )
        )
        self.db.add_all(
            [
                DocumentChunk(
                    document_id=document.id,
                    tenant_id=document.tenant_id,
                    chunk_index=chunk.chunk_index,
                    content=chunk.content,
                    token_count=chunk.token_count,
                    page_number=chunk.page_number,
                    section_heading=chunk.section_heading,
                    version=document.current_version,
                    checksum=chunk.checksum,
                    doc_metadata=chunk.metadata,
                )
                for chunk in chunks
            ]
        )
        document.status = DocumentStatus.READY
        total_tokens = sum(chunk.token_count for chunk in chunks)
        return {
            "success": True,
            "document_id": str(document.id),
            "chunks_created": len(chunks),
            "total_tokens": total_tokens,
            "avg_tokens_per_chunk": total_tokens // len(chunks),
            "total_characters": extraction.total_characters,
            "total_pages": extraction.total_pages,
            "extraction_metadata": extraction.metadata,
        }
