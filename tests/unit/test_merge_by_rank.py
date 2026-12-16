"""Retrieval merges result lists by position, not by score."""

from app.core.vector_store.schemas import SearchResult
from app.services.rag_service import _merge_by_rank


def _results(*chunk_ids, score=0.5):
    return [SearchResult(chunk_id, "document", "tenant", "text", score) for chunk_id in chunk_ids]


def _ids(results):
    return [result.chunk_id for result in results]


def test_takes_results_from_each_list_in_turn():
    low_scores = _results("a", "b", "c", score=0.01)
    high_scores = _results("x", "y", score=0.9)

    assert _ids(_merge_by_rank([low_scores, high_scores])) == ["a", "x", "b", "y", "c"]


def test_keeps_the_first_copy_of_a_repeated_chunk():
    assert _ids(_merge_by_rank([_results("a", "b"), _results("b", "a", "c")])) == ["a", "b", "c"]


def test_scores_follow_the_merged_position():
    merged = _merge_by_rank([_results("a", "b"), _results("x")])

    assert [result.score for result in merged] == [1, 1 / 2, 1 / 3]


def test_empty_lists():
    assert _merge_by_rank([]) == []
    assert _ids(_merge_by_rank([[], _results("a")])) == ["a"]
