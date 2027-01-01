"""Retrieval reranks a larger candidate pool, then cuts and compresses only the kept chunks."""

from dataclasses import replace
from uuid import uuid4

import pytest

from app.core.query_intelligence import QueryPlan, QueryType
from app.core.query_intelligence.classifier import QueryClassification
from app.core.vector_store.schemas import SearchResult, SearchResults
from app.services import rag_service
from app.services.rag_service import RAGService


def _results(*chunk_ids):
    return [
        SearchResult(chunk_id, "document", "tenant", f"text {chunk_id}", 0.5)
        for chunk_id in chunk_ids
    ]


def _ids(results):
    return [result.chunk_id for result in results]


class StubSearch:
    def __init__(self, results):
        self.results = results
        self.limits = []

    async def hybrid_search(self, query, tenant_id, limit, document_ids=None):
        self.limits.append(limit)
        return SearchResults(self.results[:limit], query, len(self.results), search_type="hybrid")


class StubReranker:
    """Reverses the order and gives scores 0.9, 0.8, 0.7, ..."""

    model_name = "stub-model"

    def __init__(self, error=None):
        self.error = error
        self.calls = []

    async def rerank(self, query, results):
        self.calls.append(_ids(results))
        if self.error:
            raise self.error
        return [
            replace(result, score=round(0.9 - 0.1 * i, 1))
            for i, result in enumerate(reversed(results))
        ]


class StubCompressor:
    def __init__(self):
        self.calls = []

    async def compress(self, query, results):
        self.calls.append(_ids(results))
        return results


def _plan(num_chunks=3, use_rerank=True, use_compression=False):
    classification = QueryClassification(QueryType.FACTUAL, 1.0, "test", num_chunks, 0.0)
    return QueryPlan(
        original_query="question",
        rewritten_query="question",
        classification=classification,
        search_queries=["question"],
        num_chunks=num_chunks,
        use_rerank=use_rerank,
        use_compression=use_compression,
    )


def _service(search, reranker=None, compressor=None):
    service = RAGService.__new__(RAGService)  # Skips the real OpenAI, Qdrant and DB clients
    service.search = search
    service.reranker = reranker or StubReranker()
    service.compressor = compressor or StubCompressor()
    return service


@pytest.fixture
def candidates(monkeypatch):
    monkeypatch.setattr(rag_service.settings, "rerank_candidates", 10)
    monkeypatch.setattr(rag_service.settings, "rerank_min_score", None)
    return _results(*"abcdefghijkl")


async def test_without_rerank_order_and_limit_are_unchanged(candidates):
    search = StubSearch(candidates)
    reranker = StubReranker()
    service = _service(search, reranker)

    results = await service._retrieve(_plan(use_rerank=False), uuid4(), None)

    assert _ids(results) == ["a", "b", "c"]
    assert search.limits == [3]
    assert reranker.calls == []


async def test_rerank_fetches_candidates_and_keeps_its_best(candidates):
    search = StubSearch(candidates)
    service = _service(search)
    plan = _plan()

    results = await service._retrieve(plan, uuid4(), None)

    assert search.limits == [10]
    assert _ids(results) == ["j", "i", "h"]
    assert [r.score for r in results] == [0.9, 0.8, 0.7]
    assert plan.trace.used("cross_encoder")
    step = next(s for s in plan.trace.steps if s.step == "rerank")
    assert step.details["candidates"] == 10
    assert step.details["kept"] == 3


async def test_reranker_failure_keeps_retrieval_order(candidates):
    service = _service(StubSearch(candidates), StubReranker(error=RuntimeError("boom")))
    plan = _plan()

    results = await service._retrieve(plan, uuid4(), None)

    assert _ids(results) == ["a", "b", "c"]
    step = next(s for s in plan.trace.steps if s.step == "rerank")
    assert step.status == "fallback"
    assert step.details["error"] == "RuntimeError"
    assert not plan.trace.used("cross_encoder")


async def test_min_score_drops_low_results(candidates, monkeypatch):
    monkeypatch.setattr(rag_service.settings, "rerank_min_score", 0.75)
    service = _service(StubSearch(candidates))

    results = await service._retrieve(_plan(num_chunks=5), uuid4(), None)

    assert _ids(results) == ["j", "i"]


async def test_compression_only_sees_kept_chunks(candidates):
    compressor = StubCompressor()
    service = _service(StubSearch(candidates), compressor=compressor)

    await service._retrieve(_plan(use_compression=True), uuid4(), None)

    assert compressor.calls == [["j", "i", "h"]]


async def test_compression_without_rerank_also_sees_only_kept_chunks(candidates):
    compressor = StubCompressor()
    service = _service(StubSearch(candidates), compressor=compressor)

    await service._retrieve(_plan(use_rerank=False, use_compression=True), uuid4(), None)

    assert compressor.calls == [["a", "b", "c"]]
