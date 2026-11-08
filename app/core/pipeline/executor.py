"""
Pipeline executor — runs the document processing pipeline.

EXECUTES THE 5-STAGE PIPELINE:
1. Validate → ensure document is processable
2. Extract → pull text from the file
3. Chunk → split into semantic chunks  
4. Embed → generate embeddings via OpenAI
5. Index → store vectors in Qdrant

Each stage:
- Reports progress to the ProgressTracker
- Handles errors with retry logic
- Saves checkpoints after completion
"""

import logging
import time
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.config import get_settings
from app.core.pipeline.retry import (
    RetryPolicy,
    retry_with_backoff,
    PermanentError,
)
from app.core.pipeline.stages import (
    DOCUMENT_PIPELINE_STAGES,
    ProgressTracker,
)
from app.models.document import Document
from app.models.jobs import Job

settings = get_settings()
logger = logging.getLogger(__name__)


class PipelineExecutor:
    """
    Executes the document processing pipeline.
    
    USAGE:
        executor = PipelineExecutor(db)
        await executor.process_document(job)
    """
    
    def __init__(self, db: AsyncSession):
        self.db = db
        self.retry_policy = RetryPolicy(
            max_retries=settings.pipeline_max_retries,
            base_delay=settings.pipeline_base_delay_seconds,
            max_delay=settings.pipeline_max_delay_seconds,
        )
    
    async def process_document(self, job: Job) -> None:
        """
        Run the full document processing pipeline.
        
        This is the main entry point. It runs each stage
        in sequence, tracking progress and handling errors.
        """
        start_time = time.time()
        
        tracker = ProgressTracker(
            db=self.db,
            job=job,
            stages=DOCUMENT_PIPELINE_STAGES,
        )
        
        try:
            # ─── Stage 1: Validate ────────────────────────────
            await tracker.start_stage("validate")
            document = await self._stage_validate(job, tracker)
            await tracker.complete_stage("validate", {
                "file_size": document.file_size,
                "mime_type": document.mime_type,
            })
            
            # ─── Stage 2: Extract ─────────────────────────────
            await tracker.start_stage("extract")
            extracted_text, page_count = await self._stage_extract(
                document, tracker
            )
            await tracker.complete_stage("extract", {
                "text_length": len(extracted_text),
                "page_count": page_count,
            })
            
            # ─── Stage 3: Chunk ───────────────────────────────
            await tracker.start_stage("chunk")
            chunks = await self._stage_chunk(extracted_text, document, tracker)
            await tracker.complete_stage("chunk", {
                "chunks_created": len(chunks),
            })
            
            # ─── Stage 4: Embed ───────────────────────────────
            await tracker.start_stage("embed")
            embedded_chunks = await self._stage_embed(chunks, tracker)
            await tracker.complete_stage("embed", {
                "embeddings_generated": len(embedded_chunks),
            })
            
            # ─── Stage 5: Index ───────────────────────────────
            await tracker.start_stage("index")
            await self._stage_index(
                embedded_chunks, document, job.tenant_id, tracker
            )
            await tracker.complete_stage("index", {
                "vectors_indexed": len(embedded_chunks),
            })
            
            # ─── Complete ─────────────────────────────────────
            processing_time = (time.time() - start_time) * 1000
            await tracker.complete(processing_time)
            
            # Update document status
            document.status = "ready"
            
            await self.db.commit()
            
            logger.info(
                f"Pipeline completed for document {document.id}: "
                f"{len(chunks)} chunks, {processing_time:.0f}ms"
            )
        
        except PermanentError as e:
            logger.error(f"Pipeline permanent failure: {e}")
            await tracker.fail(str(e))
            await self.db.commit()
            raise
        
        except Exception as e:
            logger.error(f"Pipeline failed: {e}")
            job.retry_count += 1
            
            if job.retry_count > job.max_retries:
                await tracker.fail(
                    f"Failed after {job.max_retries} retries: {str(e)}"
                )
                await self.db.commit()
                raise PermanentError(f"Max retries exceeded: {e}") from e
            
            # Mark for retry
            job.status = "retrying"
            job.error_message = f"Attempt {job.retry_count}: {str(e)}"
            await self.db.commit()
            raise
    
    # ─── Individual Stage Implementations ──────────────────────
    
    async def _stage_validate(
        self,
        job: Job,
        tracker: ProgressTracker,
    ) -> Document:
        """Validate the document exists and is processable."""
        await tracker.update_stage_progress("validate", 0.0)
        
        result = await self.db.execute(
            select(Document).where(Document.id == job.document_id)
        )
        document = result.scalar_one_or_none()
        
        if not document:
            raise PermanentError(f"Document {job.document_id} not found")
        
        # Check file size
        max_size = 100 * 1024 * 1024  # 100MB
        if document.file_size and document.file_size > max_size:
            raise PermanentError(
                f"Document too large: {document.file_size} bytes "
                f"(max: {max_size})"
            )
        
        # Check supported types
        supported = {
            "application/pdf",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "text/plain",
            "text/markdown",
            "text/html",
        }
        if document.mime_type not in supported:
            raise PermanentError(
                f"Unsupported file type: {document.mime_type}"
            )
        
        await tracker.update_stage_progress("validate", 1.0)
        return document
    
    async def _stage_extract(
        self,
        document: Document,
        tracker: ProgressTracker,
    ) -> tuple[str, int]:
        """Extract text from the document."""
        from app.core.processing import extract_text
        
        async def do_extract():
            return await extract_text(
                document.storage_path,
                document.mime_type,
                filename=document.filename,
            )
        
        text, page_count = await retry_with_backoff(
            do_extract,
            policy=self.retry_policy,
            operation_name=f"extract({document.filename})",
        )
        
        if not text or len(text.strip()) < 10:
            raise PermanentError("No text could be extracted from document")
        
        await tracker.update_stage_progress("extract", 1.0)
        return text, page_count
    
    async def _stage_chunk(
        self,
        text: str,
        document: Document,
        tracker: ProgressTracker,
    ) -> list[dict]:
        """Chunk the extracted text."""
        from app.core.processing import ChunkingEngine
        
        engine = ChunkingEngine()
        chunks = engine.chunk_text(
            text=text,
            document_id=str(document.id),
            document_title=document.title or document.filename,
        )
        
        if not chunks:
            raise PermanentError("No chunks created from document text")
        
        await tracker.update_stage_progress("chunk", 1.0)
        
        return [
            {
                "chunk_id": c.chunk_id,
                "content": c.content,
                "chunk_index": c.chunk_index,
                "page_number": c.page_number,
                "section_heading": c.section_heading,
                "token_count": c.token_count,
            }
            for c in chunks
        ]
    
    async def _stage_embed(
        self,
        chunks: list[dict],
        tracker: ProgressTracker,
    ) -> list[dict]:
        """Generate embeddings for all chunks."""
        from app.core.embeddings import EmbeddingService
        
        embedder = EmbeddingService()
        texts = [c["content"] for c in chunks]
        
        # Process in batches
        batch_size = 100
        all_embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            batch_num = i // batch_size + 1
            total_batches = (len(texts) + batch_size - 1) // batch_size
            
            # Retry each batch independently
            embeddings = await retry_with_backoff(
                embedder.embed_batch,
                batch,
                policy=self.retry_policy,
                operation_name=f"embed_batch({batch_num}/{total_batches})",
            )
            all_embeddings.extend(embeddings)
            
            # Update progress
            progress = min(1.0, (i + len(batch)) / len(texts))
            await tracker.update_stage_progress("embed", progress)
        
        # Combine chunks with embeddings
        for chunk, embedding in zip(chunks, all_embeddings):
            chunk["embedding"] = embedding
        
        return chunks
    
    async def _stage_index(
        self,
        chunks: list[dict],
        document: Document,
        tenant_id: UUID,
        tracker: ProgressTracker,
    ) -> None:
        """Index chunks in the vector database."""
        from app.core.vector_store import QdrantService
        
        qdrant = QdrantService()
        upsert_fn = getattr(qdrant, "upsert_batch", getattr(qdrant, "upsert_chunks", None))
        
        batch_size = 100
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            
            await retry_with_backoff(
                upsert_fn,
                points=[
                    {
                        "id": c["chunk_id"],
                        "vector": c["embedding"],
                        "payload": {
                            "document_id": str(document.id),
                            "tenant_id": str(tenant_id),
                            "content": c["content"],
                            "chunk_index": c["chunk_index"],
                            "page_number": c.get("page_number"),
                            "section_heading": c.get("section_heading"),
                            "document_title": document.title or document.filename,
                            "token_count": c.get("token_count", 0),
                        },
                    }
                    for c in batch
                ],
                policy=self.retry_policy,
                operation_name="qdrant_upsert",
            )
            
            progress = min(1.0, (i + len(batch)) / len(chunks))
            await tracker.update_stage_progress("index", progress)
