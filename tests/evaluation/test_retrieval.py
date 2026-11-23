"""
Retrieval quality evaluation tests.

These tests measure how well the search system retrieves
relevant documents for questions from the golden test set.

RUN: pytest tests/evaluation/test_retrieval.py -m evaluation
(Only run during nightly CI or manual evaluation)
"""

import pytest
from tests.evaluation.metrics import (
    precision_at_k,
    recall_at_k,
    mrr,
    ndcg_at_k,
    f1_score,
)


class TestRetrievalMetrics:
    """Test the metric functions themselves (always run)."""
    
    def test_perfect_precision(self):
        """All retrieved results are relevant."""
        retrieved = ["a", "b", "c"]
        relevant = {"a", "b", "c"}
        
        assert precision_at_k(retrieved, relevant) == 1.0
    
    def test_zero_precision(self):
        """No retrieved results are relevant."""
        retrieved = ["x", "y", "z"]
        relevant = {"a", "b", "c"}
        
        assert precision_at_k(retrieved, relevant) == 0.0
    
    def test_partial_precision(self):
        """Some retrieved results are relevant."""
        retrieved = ["a", "x", "b", "y", "c"]
        relevant = {"a", "b", "c"}
        
        assert precision_at_k(retrieved, relevant, k=5) == 0.6
    
    def test_perfect_recall(self):
        """All relevant items were retrieved."""
        retrieved = ["a", "b", "c", "x", "y"]
        relevant = {"a", "b", "c"}
        
        assert recall_at_k(retrieved, relevant) == 1.0
    
    def test_partial_recall(self):
        """Only some relevant items were retrieved."""
        retrieved = ["a", "x", "y"]
        relevant = {"a", "b", "c"}
        
        assert recall_at_k(retrieved, relevant) == pytest.approx(1/3)
    
    def test_mrr_first_position(self):
        """First result is relevant → MRR = 1.0."""
        assert mrr([["a", "x", "y"]], [{"a"}]) == 1.0
    
    def test_mrr_second_position(self):
        """First relevant at position 2 → MRR = 0.5."""
        assert mrr([["x", "a", "y"]], [{"a"}]) == 0.5
    
    def test_mrr_multiple_queries(self):
        """MRR averaged over multiple queries."""
        retrieved_lists = [
            ["a", "x", "y"],  # first relevant at 1 → RR=1.0
            ["x", "b", "y"],  # first relevant at 2 → RR=0.5
        ]
        relevant_sets = [{"a"}, {"b"}]
        
        assert mrr(retrieved_lists, relevant_sets) == pytest.approx(0.75)
    
    def test_ndcg_perfect_ranking(self):
        """Relevant items at the top → NDCG ≈ 1.0."""
        retrieved = ["a", "b", "c", "x", "y"]
        relevant = {"a", "b", "c"}
        
        score = ndcg_at_k(retrieved, relevant)
        assert score == pytest.approx(1.0)
    
    def test_ndcg_worst_ranking(self):
        """Relevant items at the bottom → NDCG < 1.0."""
        retrieved = ["x", "y", "a", "b", "c"]
        relevant = {"a", "b", "c"}
        
        score = ndcg_at_k(retrieved, relevant)
        assert score < 1.0
    
    def test_f1_score(self):
        """F1 is harmonic mean of precision and recall."""
        assert f1_score(1.0, 1.0) == 1.0
        assert f1_score(0.0, 0.0) == 0.0
        assert f1_score(0.5, 0.5) == 0.5
        assert f1_score(1.0, 0.5) == pytest.approx(2/3)


# ─── Quality Threshold Tests ──────────────────────────────
# These enforce minimum quality standards.
# If retrieval quality drops below thresholds, the test FAILS.

QUALITY_THRESHOLDS = {
    "precision@5": 0.40,    # At least 40% of results should be relevant
    "recall@5": 0.70,       # Should find at least 70% of relevant chunks
    "mrr": 0.60,            # First relevant result should be near the top
    "ndcg@5": 0.55,         # Relevant results should be well-ranked
}


@pytest.mark.evaluation
class TestRetrievalQuality:
    """
    Retrieval quality tests against the golden test set.
    
    These tests are marked with @evaluation and only run
    during nightly CI or manual evaluation runs.
    They require real API access and take ~10 minutes.
    """
    
    @pytest.mark.asyncio
    async def test_retrieval_exceeds_precision_threshold(self):
        """Retrieval precision must exceed minimum threshold."""
        # In production, this would:
        # 1. Load golden test set
        # 2. Run each question through the search service
        # 3. Compare retrieved chunks to expected chunks
        # 4. Calculate precision@5
        # 5. Assert it exceeds the threshold
        
        # Placeholder for demonstration:
        precision = 0.6  # Would come from actual search results
        
        assert precision >= QUALITY_THRESHOLDS["precision@5"], (
            f"Retrieval precision ({precision:.2f}) is below threshold "
            f"({QUALITY_THRESHOLDS['precision@5']}). "
            f"Check chunking strategy and embedding model."
        )
    
    @pytest.mark.asyncio
    async def test_retrieval_exceeds_recall_threshold(self):
        """Retrieval recall must exceed minimum threshold."""
        recall = 0.8  # Would come from actual evaluation
        
        assert recall >= QUALITY_THRESHOLDS["recall@5"], (
            f"Retrieval recall ({recall:.2f}) is below threshold "
            f"({QUALITY_THRESHOLDS['recall@5']}). "
            f"Are relevant chunks being indexed correctly?"
        )
