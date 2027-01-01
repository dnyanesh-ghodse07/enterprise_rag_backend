"""
Enhanced RAG service with query intelligence.

1. Query classification → adapts strategy per question
2. Query rewriting → better search for follow-ups
3. Multi-query retrieval → broader coverage
4. HyDE → better embeddings for vague queries
5. Contextual compression → less noise in context
   (optional) Cross-encoder reranking → best chunks first
6. Conversational handling → no unnecessary search
"""

import json
import logging
import time
from dataclasses import replace
from itertools import chain, zip_longest
from typing import AsyncIterator
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.core.llm import LLMResponse, OpenAIClient, PromptBuilder
from app.core.query_intelligence import (
    ContextualCompressor,
    HyDEGenerator,
    QueryPlan,
    QueryRouter,
    QueryType,
    get_reranker,
)
from app.core.tracing import (
    SpanKind,
    record_documents,
    record_reranker,
    set_error,
    set_input,
    set_output,
    set_session,
    span,
    traced,
)
from app.core.vector_store.schemas import SearchResult
from app.models.document import DocumentStatus
from app.schemas.chat import ChatMetadata, TokenUsage
from app.services.conversation_service import ConversationService
from app.services.document_service import DocumentService
from app.services.search_service import SearchService

settings = get_settings()
logger = logging.getLogger(__name__)

MAX_LISTED_DOCUMENTS = 50


def _merge_by_rank(result_lists: list[list[SearchResult]]) -> list[SearchResult]:
    """
    Take results from each list in turn, keeping each chunk once.

    Scores from different searches use different scales, so only positions
    are compared. The merged position becomes the new score.
    """
    unique_results: dict[str, SearchResult] = {}
    for result in chain.from_iterable(zip_longest(*result_lists)):
        if result is not None:
            unique_results.setdefault(result.chunk_id, result)

    return [
        replace(result, score=1 / position)
        for position, result in enumerate(unique_results.values(), 1)
    ]


def _format_sources(results: list[SearchResult]) -> list[dict]:
    """Describe the chunks given to the model; index matches the citation number."""
    return [
        {
            "index": i,
            "document_id": r.document_id,
            "document_title": r.document_title,
            "page_number": r.page_number,
            "section_heading": r.section_heading,
            "relevance_score": round(r.score, 3),
            "content": r.content,
        }
        for i, r in enumerate(results, 1)
    ]


class RAGService:
    """
    Enhanced RAG service with query intelligence.

    Pipeline:
    1. Classify query → determine strategy
    2. Rewrite query → improve search quality
    3. Retrieve → search with optimal strategy
    4. Post-process → rerank (if enabled), keep the planned chunk count, compress
    5. Generate → LLM with optimized context
    6. Persist → save to conversation history
    """

    def __init__(self, db: AsyncSession):
        self.db = db
        self.search = SearchService(db)
        self.conversation_svc = ConversationService(db)
        self.prompt_builder = PromptBuilder()
        self.llm = OpenAIClient()
        self.router = QueryRouter()
        self.compressor = ContextualCompressor()
        self.hyde = HyDEGenerator()
        self.reranker = get_reranker()

    @traced("rag.ask", SpanKind.CHAIN)
    async def ask(
        self,
        question: str,
        user_id: UUID,
        tenant_id: UUID,
        conversation_id: UUID | None = None,
        document_ids: list[UUID] | None = None,
    ) -> dict:
        """
        Ask a question with intelligent query processing.

        Enhanced flow:
        1. Load conversation
        2. Route query (classify + rewrite + plan)
        3. Execute retrieval strategy
        4. Post-process results
        5. Generate answer
        6. Save history
        """
        start_time = time.time()

        # ─── Step 1: Load conversation ────────────────────────
        conversation = await self.conversation_svc.get_or_create(
            conversation_id=conversation_id,
            user_id=user_id,
            tenant_id=tenant_id,
        )
        set_session(conversation.id)

        chat_history = self.conversation_svc.get_history_as_messages(conversation)

        # ─── Step 2: Route query ──────────────────────────────
        plan = await self.router.plan(question, chat_history)

        logger.info(
            f"Query plan: type={plan.classification.query_type.value}, "
            f"chunks={plan.num_chunks}, "
            f"multi_query={plan.use_multi_query}, "
            f"hyde={plan.use_hyde}, "
            f"compress={plan.use_compression}, "
            f"rerank={plan.use_rerank}"
        )

        # ─── Step 3: Handle non-retrieval queries ─────────────
        direct_response = await self._direct_response(plan, tenant_id)
        if direct_response:
            # Conversational or document list — respond directly
            await self.conversation_svc.add_message(
                conversation=conversation,
                role="user",
                content=question,
            )
            await self.conversation_svc.add_message(
                conversation=conversation,
                role="assistant",
                content=direct_response,
            )
            await self.db.commit()
            set_output(direct_response)

            return {
                "answer": direct_response,
                "conversation_id": str(conversation.id),
                "sources": [],
                "metadata": self._metadata(plan, conversation.id, start_time),
            }

        # ─── Steps 4-5: Retrieve and post-process ─────────────
        final_results = await self._retrieve(plan, tenant_id, document_ids)

        # ─── Step 6: Build prompt and generate ────────────────
        prompt = self.prompt_builder.build(
            question=plan.rewritten_query,
            search_results=final_results,
            chat_history=chat_history,
        )

        with plan.trace.step("generate_answer", method="llm_completion") as step:
            llm_response = await self.llm.generate(
                messages=prompt.messages,
                temperature=plan.temperature,
                max_tokens=settings.llm_max_tokens,
            )
            step.details = {
                "temperature": plan.temperature,
                "context_chunks": len(prompt.results),
            }

        # ─── Step 7: Save to history ──────────────────────────
        sources = _format_sources(prompt.results)
        await self.conversation_svc.add_message(
            conversation=conversation,
            role="user",
            content=question,
        )
        await self.conversation_svc.add_message(
            conversation=conversation,
            role="assistant",
            content=llm_response.content,
            sources_used=len(prompt.results),
            model_used=llm_response.model,
            sources=sources,
        )
        await self.db.commit()
        set_output(llm_response.content)

        # ─── Step 8: Format response ─────────────────────────
        return {
            "answer": llm_response.content,
            "conversation_id": str(conversation.id),
            # Only the chunks that fit in the prompt
            "sources": sources,
            "metadata": self._metadata(
                plan, conversation.id, start_time, prompt.results, llm_response
            ),
        }

    @staticmethod
    def _metadata(
        plan: QueryPlan,
        conversation_id: UUID,
        start_time: float,
        results: list[SearchResult] | None = None,
        llm_response: LLMResponse | None = None,
    ) -> dict:
        """
        Summarize how the question was answered, and log the detailed steps.

        Techniques count as used only if they ran successfully, not if planned.
        """
        logger.info(
            "Query trace: conversation=%s, %s",
            conversation_id,
            json.dumps(plan.trace.to_dict()),
        )

        was_rewritten = plan.rewritten_query != plan.original_query
        metadata = ChatMetadata(
            query_type=plan.classification.query_type.value,
            rewritten_query=plan.rewritten_query if was_rewritten else None,
            search_type=plan.trace.search_type,
            chunks_retrieved=len(results or []),
            multi_query_used=plan.trace.used("multi_query"),
            hyde_used=plan.trace.used("hyde"),
            compression_used=plan.trace.used("llm_extraction"),
            rerank_used=plan.trace.used("cross_encoder"),
            total_time_ms=round((time.time() - start_time) * 1000, 2),
        )
        if llm_response:
            metadata.model = llm_response.model
            metadata.tokens = TokenUsage(
                input=llm_response.input_tokens,
                output=llm_response.output_tokens,
                total=llm_response.total_tokens,
                cost_estimate_usd=round(llm_response.cost_estimate, 6),
            )
        return metadata.model_dump()

    async def _direct_response(self, plan: QueryPlan, tenant_id: UUID) -> str | None:
        """Return the answer for queries that need no retrieval, else None."""
        if plan.classification.query_type == QueryType.META:
            with plan.trace.step("list_documents", method="document_lookup"):
                return await self._document_list_response(tenant_id)
        if plan.direct_response:
            with plan.trace.step("direct_response", method="predefined_reply"):
                return plan.direct_response
        return None

    async def _document_list_response(self, tenant_id: UUID) -> str:
        """List the tenant's active documents as Markdown, newest first."""
        documents = await DocumentService(self.db).list_documents(
            tenant_id=tenant_id, page_size=MAX_LISTED_DOCUMENTS
        )
        if not documents.items:
            return "You don't have any documents yet. Upload one to get started."

        noun = "document" if documents.total == 1 else "documents"
        heading = f"You have {documents.total} {noun}"
        if documents.total > len(documents.items):
            heading += f". Here are the {len(documents.items)} most recent"

        lines = []
        for document in documents.items:
            # Documents that are not ready cannot be searched yet
            is_ready = document.status == DocumentStatus.READY.value
            note = "" if is_ready else f" ({document.status})"
            lines.append(f"- {document.title}{note}")
        return f"{heading}:\n\n" + "\n".join(lines)

    @traced("rag.retrieve", SpanKind.RETRIEVER)
    async def _retrieve(
        self,
        plan: QueryPlan,
        tenant_id: UUID,
        document_ids: list[UUID] | None,
    ) -> list[SearchResult]:
        """Run the planned searches, rerank, keep the planned chunk count, and compress."""
        set_input(plan.rewritten_query)
        results = await self._execute_retrieval(
            plan=plan,
            tenant_id=tenant_id,
            document_ids=document_ids,
        )
        results = await self._rerank(plan, results)
        # Cut before compressing, so compression only pays for chunks the model sees
        final_results = await self._compress(plan, results[: plan.num_chunks])
        record_documents(final_results)
        return final_results

    async def _execute_retrieval(
        self,
        plan: QueryPlan,
        tenant_id: UUID,
        document_ids: list[UUID] | None = None,
    ) -> list[SearchResult]:
        """
        Execute the retrieval strategy defined in the query plan.

        Supports:
        - Hybrid search (meaning and keywords) for each planned query
        - Multi-query search (union of multiple queries)
        - HyDE-enhanced search

        Returns unique chunks, best first.
        """
        result_lists: list[list[SearchResult]] = []
        # Reranking needs a larger pool to choose the best chunks from
        limit = (
            max(plan.num_chunks, settings.rerank_candidates) if plan.use_rerank else plan.num_chunks
        )

        for query in plan.search_queries:
            with plan.trace.step("search", method="hybrid") as step:
                results = await self.search.hybrid_search(
                    query=query,
                    tenant_id=tenant_id,
                    limit=limit,
                    document_ids=document_ids,
                )
                step.method = results.search_type
                if results.search_type != "hybrid":
                    # Semantic search was unavailable
                    step.status = "fallback"
                step.details = {
                    "query": query,
                    "chunks_found": len(results.results),
                    **results.details,
                }
            result_lists.append(results.results)

        if plan.use_hyde:
            # HyDE: embed hypothetical answer instead of question
            with plan.trace.step("search", method="hyde") as step:
                hyde_vector, hypothetical = await self.hyde.get_hyde_embedding(plan.rewritten_query)
                if hypothetical == plan.rewritten_query:
                    # Generation failed, so the question itself was embedded
                    step.status = "fallback"

                results = await self.search.vector_search(
                    query_vector=hyde_vector,
                    tenant_id=tenant_id,
                    limit=limit,
                    document_ids=document_ids,
                )
                step.details = {
                    "hypothetical_answer": hypothetical,
                    "chunks_found": len(results.results),
                }
            result_lists.append(results.results)

        with plan.trace.step("merge_results", method="rank_merge") as step:
            merged = _merge_by_rank(result_lists)
            step.details = {
                "chunks_before": sum(len(results) for results in result_lists),
                "unique_chunks": len(merged),
                "chunk_limit": plan.num_chunks,
            }
        return merged

    async def _rerank(self, plan: QueryPlan, results: list[SearchResult]) -> list[SearchResult]:
        """
        Reorder results by cross-encoder relevance, if the plan asks for it.

        A failure keeps the retrieval order, so the question is still answered.
        """
        if not plan.use_rerank or not results:
            return results

        model_name = self.reranker.model_name
        with (
            plan.trace.step("rerank", method="cross_encoder") as step,
            span("rag.rerank", SpanKind.RERANKER),
        ):
            step.details = {"candidates": len(results), "model": model_name}
            try:
                reranked = await self.reranker.rerank(plan.rewritten_query, results)
            except Exception as exc:
                logger.warning("Reranking failed, keeping retrieval order", exc_info=True)
                set_error(exc)
                step.status = "fallback"
                step.details["error"] = type(exc).__name__
                return results

            min_score = settings.rerank_min_score
            if min_score is not None:
                reranked = [result for result in reranked if result.score >= min_score]

            kept = reranked[: plan.num_chunks]
            record_reranker(plan.rewritten_query, model_name, plan.num_chunks, results, kept)
            step.details |= {
                "kept": len(kept),
                "min_score": min_score,
                "top_score": round(kept[0].score, 4) if kept else None,
            }
        return reranked

    async def _compress(self, plan: QueryPlan, results: list[SearchResult]) -> list[SearchResult]:
        """Keep only the relevant parts of each chunk, if the plan asks for it."""
        if not plan.use_compression or not results:
            return results

        with plan.trace.step("compress_context", method="llm_extraction") as step:
            compressed = await self.compressor.compress(plan.rewritten_query, results)
            step.details = {
                "chunks_before": len(results),
                "chunks_after": len(compressed),
                "characters_before": sum(len(r.content) for r in results),
                "characters_after": sum(len(r.content) for r in compressed),
            }
        return compressed

    @traced("rag.ask_stream", SpanKind.CHAIN)
    async def ask_stream(
        self,
        question: str,
        user_id: UUID,
        tenant_id: UUID,
        conversation_id: UUID | None = None,
        document_ids: list[UUID] | None = None,
    ) -> AsyncIterator[str]:
        """
        Stream version of ask with query intelligence.

        Same query planning but with streamed LLM output.
        """
        start_time = time.time()

        # ─── Steps 1-5: Same as complete mode ─────────────────
        conversation = await self.conversation_svc.get_or_create(
            conversation_id=conversation_id,
            user_id=user_id,
            tenant_id=tenant_id,
        )
        set_session(conversation.id)

        chat_history = self.conversation_svc.get_history_as_messages(conversation)

        plan = await self.router.plan(question, chat_history)

        # Send query plan info
        yield f"data: {json.dumps({'type': 'plan', 'query_type': plan.classification.query_type.value, 'rewritten_query': plan.rewritten_query})}\n\n"

        # Handle non-retrieval queries
        direct_response = await self._direct_response(plan, tenant_id)
        if direct_response:
            await self.conversation_svc.add_message(
                conversation=conversation,
                role="user",
                content=question,
            )
            await self.conversation_svc.add_message(
                conversation=conversation,
                role="assistant",
                content=direct_response,
            )
            await self.db.commit()
            set_output(direct_response)

            yield f"data: {json.dumps({'type': 'token', 'content': direct_response})}\n\n"
            metadata = self._metadata(plan, conversation.id, start_time)
            yield f"data: {json.dumps({'type': 'done', 'conversation_id': str(conversation.id), 'metadata': metadata})}\n\n"
            return

        final_results = await self._retrieve(plan, tenant_id, document_ids)

        prompt = self.prompt_builder.build(
            question=plan.rewritten_query,
            search_results=final_results,
            chat_history=chat_history,
        )

        # Send only the sources that fit in the prompt
        sources = _format_sources(prompt.results)
        yield f"data: {json.dumps({'type': 'sources', 'sources': sources})}\n\n"

        full_response = []
        with plan.trace.step("generate_answer", method="llm_stream") as step:
            step.details = {
                "temperature": plan.temperature,
                "context_chunks": len(prompt.results),
            }
            async for token in self.llm.stream(
                messages=prompt.messages,
                temperature=plan.temperature,
                max_tokens=settings.llm_max_tokens,
            ):
                full_response.append(token)
                yield f"data: {json.dumps({'type': 'token', 'content': token})}\n\n"

        # Save to history
        complete_answer = "".join(full_response)
        await self.conversation_svc.add_message(
            conversation=conversation,
            role="user",
            content=question,
        )
        await self.conversation_svc.add_message(
            conversation=conversation,
            role="assistant",
            content=complete_answer,
            sources_used=len(prompt.results),
            model_used=settings.llm_model,
            sources=sources,
        )
        await self.db.commit()
        set_output(complete_answer)

        metadata = self._metadata(
            plan, conversation.id, start_time, prompt.results, self.llm.last_stream
        )
        yield f"data: {json.dumps({'type': 'done', 'conversation_id': str(conversation.id), 'metadata': metadata})}\n\n"
