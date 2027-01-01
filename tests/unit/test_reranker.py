"""The cross-encoder reranker scores and orders chunks; the real model is never loaded."""

import pytest

from app.core.query_intelligence.reranker import CrossEncoderReranker, _sigmoid
from app.core.vector_store.schemas import SearchResult


class FakeModel:
    def __init__(self, logits):
        self.logits = logits
        self.calls = []

    def rerank(self, query, documents):
        self.calls.append((query, list(documents)))
        return iter(self.logits)


def _reranker(model):
    reranker = CrossEncoderReranker("fake-model")
    reranker._model = model
    return reranker


def _results(*chunk_ids):
    return [
        SearchResult(chunk_id, "document", "tenant", f"text {chunk_id}", 0.5)
        for chunk_id in chunk_ids
    ]


async def test_orders_by_score_with_sigmoid_scores():
    model = FakeModel([-2.0, 5.0, 0.0])
    reranked = await _reranker(model).rerank("question", _results("a", "b", "c"))

    assert [r.chunk_id for r in reranked] == ["b", "c", "a"]
    assert all(0 < r.score < 1 for r in reranked)
    assert reranked[1].score == pytest.approx(0.5)
    assert model.calls == [("question", ["text a", "text b", "text c"])]


async def test_keeps_the_other_fields():
    reranked = await _reranker(FakeModel([1.0])).rerank("q", _results("a"))

    assert (reranked[0].chunk_id, reranked[0].content) == ("a", "text a")


async def test_empty_input_does_not_call_the_model():
    model = FakeModel([])

    assert await _reranker(model).rerank("q", []) == []
    assert model.calls == []


async def test_score_count_mismatch_raises():
    with pytest.raises(RuntimeError):
        await _reranker(FakeModel([1.0])).rerank("q", _results("a", "b"))


def test_sigmoid_handles_extreme_logits():
    assert _sigmoid(1000) == 1.0
    assert _sigmoid(-1000) == 0.0
