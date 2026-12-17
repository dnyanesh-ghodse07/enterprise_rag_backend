"""
Search service — semantic search over document chunks.

THE HEART OF OUR RAG SYSTEM:
1. User asks a question
2. We embed the question
3. We search Qdrant for similar chunks
4. We return the most relevant chunks with metadata
5. (Day 6: We send these chunks to the LLM for answering)

SEARCH MODES:
- Semantic: Vector similarity search (default)
- Keyword: PostgreSQL full-text search (fallback)
- Hybrid: Both combined with Reciprocal Rank Fusion
"""

import logging
import re
import time
from uuid import UUID

from sqlalchemy import ColumnElement, Text, and_, cast, func, select
from sqlalchemy.dialects.postgresql import TSQUERY
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.embeddings import EmbeddingService
from app.core.exceptions import ExternalServiceError
from app.core.vector_store import QdrantService, SearchResult, SearchResults
from app.models.document import Document
from app.models.document_chunk import DocumentChunk

logger = logging.getLogger(__name__)

# Must match the language of DocumentChunk.content_tsv
TEXT_SEARCH_LANGUAGE = "english"
EXCLUDED_WORD = re.compile(r"(?<!\S)-\S+")


def _all_words_query(query: str) -> ColumnElement:
    """Match every word. Supports "exact phrases" and -excluded words."""
    return func.websearch_to_tsquery(TEXT_SEARCH_LANGUAGE, query)


def _any_word_query(query: str) -> ColumnElement:
    """Match at least one word. Phrases and IDs such as ERR-4021 stay whole."""
    # "a OR NOT b" would match almost every chunk, so drop the excluded words
    wanted_words = EXCLUDED_WORD.sub(" ", query)
    all_words = cast(_all_words_query(wanted_words), Text)
    return cast(func.replace(all_words, " & ", " | "), TSQUERY)


class SearchService:
    """
    Semantic search over tenant-scoped document chunks.

    EVERY search method requires tenant_id.
    There is no "search everything" function.
    """

    def __init__(self, db: AsyncSession):
        self.db = db

    async def semantic_search(
        self,
        query: str,
        tenant_id: UUID,
        limit: int = 10,
        score_threshold: float | None = None,
        document_ids: list[UUID] | None = None,
    ) -> SearchResults:
        """
        Perform semantic search using vector similarity.

        FLOW:
        1. Embed the query using OpenAI
        2. Search Qdrant for similar vectors
        3. Filter by tenant_id (mandatory)
        4. Return ranked results with scores

        Args:
            query: The user's question or search text
            tenant_id: REQUIRED. Only searches this tenant's documents.
            limit: Maximum results to return
            score_threshold: Minimum similarity (0.0-1.0)
            document_ids: Optional. Restrict to specific documents.
        """
        if not query.strip():
            return SearchResults(results=[], query=query, total_found=0)

        start_time = time.time()

        # ─── Step 1: Embed the query ──────────────────────────
        embedder = EmbeddingService()
        try:
            query_vector = await embedder.embed_query(query)
        except Exception as exc:
            raise ExternalServiceError(
                "search embeddings", "Could not run semantic search"
            ) from exc
        finally:
            await embedder.client.close()

        # ─── Step 2: Search Qdrant ────────────────────────────
        results = await self.vector_search(
            query_vector=query_vector,
            tenant_id=tenant_id,
            limit=limit,
            score_threshold=score_threshold,
            document_ids=document_ids,
        )

        results.query = query
        results.search_time_ms = round((time.time() - start_time) * 1000, 2)

        logger.info(
            "Search returned %s results in %s ms", results.total_found, results.search_time_ms
        )

        return results

    async def vector_search(
        self,
        query_vector: list[float],
        tenant_id: UUID,
        limit: int,
        score_threshold: float | None = None,
        document_ids: list[UUID] | None = None,
    ) -> SearchResults:
        qdrant = QdrantService()
        try:
            results = await qdrant.search(
                query_vector=query_vector,
                tenant_id=str(tenant_id),
                limit=min(limit * 5, 500),
                score_threshold=score_threshold,
                document_ids=[str(document_id) for document_id in document_ids]
                if document_ids
                else None,
            )
        finally:
            await qdrant.client.close()

        candidates = []
        for hit in results.results:
            try:
                candidates.append((hit, UUID(hit.document_id), UUID(hit.chunk_id)))
            except ValueError, TypeError, AttributeError:
                continue
        if not candidates:
            return SearchResults(results=[], query=results.query, total_found=0)

        current_chunk = and_(
            DocumentChunk.document_id == Document.id,
            DocumentChunk.tenant_id == tenant_id,
            DocumentChunk.version == Document.current_version,
        )
        has_chunks = select(DocumentChunk.id).where(current_chunk).correlate(Document).exists()
        rows = (
            await self.db.execute(
                select(Document.id, Document.current_version, has_chunks, DocumentChunk.id)
                .outerjoin(
                    DocumentChunk,
                    and_(
                        current_chunk,
                        DocumentChunk.id.in_({chunk_id for _, _, chunk_id in candidates}),
                    ),
                )
                .where(
                    Document.id.in_({document_id for _, document_id, _ in candidates}),
                    Document.tenant_id == tenant_id,
                    Document.is_active.is_(True),
                )
            )
        ).all()
        versions = {
            document_id: (version, has_current_chunks)
            for document_id, version, has_current_chunks, _ in rows
        }
        matching_chunks = {(document_id, chunk_id) for document_id, _, _, chunk_id in rows}
        visible = []
        for hit, document_id, chunk_id in candidates:
            current = versions.get(document_id)
            if current is None or hit.version != current[0]:
                continue
            # Older background jobs indexed Qdrant without creating PostgreSQL chunks.
            legacy = not hit.metadata.get("canonical_chunk") and not current[1]
            if legacy or (document_id, chunk_id) in matching_chunks:
                visible.append(hit)
        results.results = visible[:limit]
        results.total_found = len(results.results)
        return results

    async def keyword_search(
        self,
        query: str,
        tenant_id: UUID,
        limit: int = 10,
        document_ids: list[UUID] | None = None,
    ) -> SearchResults:
        """
        Full-text keyword search using PostgreSQL.

        This is useful when:
        - Looking for exact terms (product codes, names)
        - OpenAI embedding API is down
        - User wants exact phrase matching (with quotes)

        Chunks containing every word are preferred. Long questions rarely
        match that way, so chunks containing any word are the second choice.

        Args:
            query: The user's question or search text
            tenant_id: REQUIRED. Only searches this tenant's documents.
            limit: Maximum results to return
            document_ids: Optional. Restrict to specific documents.
        """
        start_time = time.time()

        results: list[SearchResult] = []
        for match_mode, text_query in (
            ("all_words", _all_words_query(query)),
            ("any_word", _any_word_query(query)),
        ):
            results = await self._full_text_matches(text_query, tenant_id, limit, document_ids)
            if results:
                break

        return SearchResults(
            results=results,
            query=query,
            total_found=len(results),
            search_time_ms=round((time.time() - start_time) * 1000, 2),
            search_type="keyword",
            details={
                "keyword_matches": len(results),
                "keyword_match_mode": match_mode if results else None,
            },
        )

    async def _full_text_matches(
        self,
        text_query: ColumnElement,
        tenant_id: UUID,
        limit: int,
        document_ids: list[UUID] | None,
    ) -> list[SearchResult]:
        """Return the visible chunks matching a tsquery, best first."""
        rank = func.ts_rank_cd(DocumentChunk.content_tsv, text_query)
        statement = (
            select(DocumentChunk, Document.title, rank)
            .join(Document, Document.id == DocumentChunk.document_id)
            .where(
                DocumentChunk.tenant_id == tenant_id,
                Document.tenant_id == tenant_id,
                Document.is_active.is_(True),
                DocumentChunk.version == Document.current_version,
                DocumentChunk.content_tsv.bool_op("@@")(text_query),
            )
            .order_by(rank.desc(), DocumentChunk.id)
            .limit(limit)
        )
        if document_ids:
            statement = statement.where(DocumentChunk.document_id.in_(document_ids))

        rows = (await self.db.execute(statement)).all()
        return [
            SearchResult(
                chunk_id=str(chunk.id),
                document_id=str(chunk.document_id),
                tenant_id=str(chunk.tenant_id),
                content=chunk.content,
                score=score,
                chunk_index=chunk.chunk_index,
                page_number=chunk.page_number,
                section_heading=chunk.section_heading,
                document_title=title,
                version=chunk.version,
                token_count=chunk.token_count,
            )
            for chunk, title, score in rows
        ]

    async def hybrid_search(
        self,
        query: str,
        tenant_id: UUID,
        limit: int = 10,
        semantic_weight: float = 0.5,
        keyword_weight: float = 0.5,
        document_ids: list[UUID] | None = None,
    ) -> SearchResults:
        """
        Hybrid search combining semantic and keyword results.

        Uses Reciprocal Rank Fusion (RRF) to merge results:

        RRF score = Σ (weight_i / (k + rank_i))

        Where:
        - k = 60 (standard constant)
        - rank_i = position in result list (1-indexed)
        - weight_i = semantic_weight or keyword_weight

        This ensures:
        - Top semantic results get high scores
        - Top keyword results get high scores
        - Results appearing in BOTH lists get boosted

        WHY RRF INSTEAD OF SIMPLE AVERAGING:
        Semantic scores (0.0-1.0) and keyword scores have
        different distributions. Direct averaging is unfair.
        RRF only uses RANK (position), not raw scores.

        WHY EQUAL WEIGHTS:
        With k = 60, scores fall slowly with rank. At 0.7 / 0.3 the best
        keyword-only result ranks below dozens of semantic results.
        """
        start_time = time.time()

        # Run both searches
        fetch_limit = limit * 2  # Fetch more to have enough after fusion

        try:
            semantic_results = await self.semantic_search(
                query,
                tenant_id,
                limit=fetch_limit,
                document_ids=document_ids,
            )
        except ExternalServiceError:
            logger.warning("Semantic search unavailable, using keyword search", exc_info=True)
            return await self.keyword_search(
                query,
                tenant_id,
                limit=limit,
                document_ids=document_ids,
            )
        keyword_results = await self.keyword_search(
            query,
            tenant_id,
            limit=fetch_limit,
            document_ids=document_ids,
        )

        # ─── Reciprocal Rank Fusion ───────────────────────────
        k = 60  # Standard RRF constant
        rrf_scores: dict[str, float] = {}
        result_map: dict[str, SearchResult] = {}

        # Score semantic results
        for rank, result in enumerate(semantic_results.results, 1):
            chunk_id = result.chunk_id
            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0) + semantic_weight / (k + rank)
            result_map[chunk_id] = result

        # Score keyword results
        for rank, result in enumerate(keyword_results.results, 1):
            chunk_id = result.chunk_id
            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0) + keyword_weight / (k + rank)
            # Only update result_map if not already present (prefer semantic version)
            if chunk_id not in result_map:
                result_map[chunk_id] = result

        # Sort by RRF score
        sorted_ids = sorted(rrf_scores, key=rrf_scores.get, reverse=True)

        # Build final results
        final_results = []
        for chunk_id in sorted_ids[:limit]:
            result = result_map[chunk_id]
            result.score = rrf_scores[chunk_id]
            result.metadata["search_type"] = "hybrid"
            final_results.append(result)

        search_time_ms = (time.time() - start_time) * 1000

        return SearchResults(
            results=final_results,
            query=query,
            total_found=len(final_results),
            search_time_ms=round(search_time_ms, 2),
            search_type="hybrid",
            details={
                "semantic_matches": len(semantic_results.results),
                **keyword_results.details,
            },
        )
