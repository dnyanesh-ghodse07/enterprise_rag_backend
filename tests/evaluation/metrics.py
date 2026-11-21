"""
Retrieval evaluation metrics.

These functions calculate standard IR (Information Retrieval)
metrics for evaluating how well our RAG system retrieves
relevant documents.

USAGE:
  from tests.evaluation.metrics import precision_at_k, recall_at_k, mrr
  
  relevant = {"chunk_1", "chunk_2", "chunk_3"}
  retrieved = ["chunk_1", "chunk_5", "chunk_2", "chunk_7", "chunk_3"]
  
  p = precision_at_k(retrieved, relevant, k=5)  # 3/5 = 0.6
  r = recall_at_k(retrieved, relevant, k=5)     # 3/3 = 1.0
  m = mrr([retrieved], [relevant])               # 1/1 = 1.0
"""

import math


def precision_at_k(
    retrieved: list[str],
    relevant: set[str],
    k: int | None = None,
) -> float:
    """
    Precision@K: fraction of retrieved results that are relevant.
    
    P@K = |relevant ∩ retrieved[:k]| / k
    
    Args:
        retrieved: list of retrieved chunk IDs (ordered by rank)
        relevant: set of known relevant chunk IDs
        k: number of results to consider (None = use all)
    
    Returns:
        Precision score between 0.0 and 1.0
    """
    if k is None:
        k = len(retrieved)
    
    if k == 0:
        return 0.0
    
    top_k = retrieved[:k]
    relevant_in_top_k = sum(1 for r in top_k if r in relevant)
    
    return relevant_in_top_k / k


def recall_at_k(
    retrieved: list[str],
    relevant: set[str],
    k: int | None = None,
) -> float:
    """
    Recall@K: fraction of relevant items that were retrieved.
    
    R@K = |relevant ∩ retrieved[:k]| / |relevant|
    
    Args:
        retrieved: list of retrieved chunk IDs (ordered by rank)
        relevant: set of known relevant chunk IDs
        k: number of results to consider (None = use all)
    
    Returns:
        Recall score between 0.0 and 1.0
    """
    if not relevant:
        return 0.0
    
    if k is None:
        k = len(retrieved)
    
    top_k = retrieved[:k]
    relevant_in_top_k = sum(1 for r in top_k if r in relevant)
    
    return relevant_in_top_k / len(relevant)


def mrr(
    retrieved_lists: list[list[str]],
    relevant_sets: list[set[str]],
) -> float:
    """
    Mean Reciprocal Rank (MRR): average of 1/rank of first relevant result.
    
    MRR = (1/|Q|) × Σ (1/rank_i)
    
    Args:
        retrieved_lists: list of retrieved ID lists (one per query)
        relevant_sets: list of relevant ID sets (one per query)
    
    Returns:
        MRR score between 0.0 and 1.0
    """
    if not retrieved_lists:
        return 0.0
    
    reciprocal_ranks = []
    
    for retrieved, relevant in zip(retrieved_lists, relevant_sets):
        rr = 0.0
        for rank, item in enumerate(retrieved, 1):
            if item in relevant:
                rr = 1.0 / rank
                break
        reciprocal_ranks.append(rr)
    
    return sum(reciprocal_ranks) / len(reciprocal_ranks)


def ndcg_at_k(
    retrieved: list[str],
    relevant: set[str],
    k: int | None = None,
) -> float:
    """
    Normalized Discounted Cumulative Gain (NDCG@K).
    
    Measures ranking quality — are the best results at the top?
    
    NDCG@K = DCG@K / ideal_DCG@K
    
    Uses binary relevance (1 if relevant, 0 if not).
    """
    if k is None:
        k = len(retrieved)
    
    if k == 0 or not relevant:
        return 0.0
    
    top_k = retrieved[:k]
    
    # DCG: sum of relevance / log2(rank + 1)
    dcg = sum(
        (1.0 if item in relevant else 0.0) / math.log2(rank + 2)
        for rank, item in enumerate(top_k)
    )
    
    # Ideal DCG: all relevant items at the top
    ideal_count = min(len(relevant), k)
    ideal_dcg = sum(
        1.0 / math.log2(rank + 2)
        for rank in range(ideal_count)
    )
    
    if ideal_dcg == 0:
        return 0.0
    
    return dcg / ideal_dcg


def f1_score(precision: float, recall: float) -> float:
    """Harmonic mean of precision and recall."""
    if precision + recall == 0:
        return 0.0
    return 2 * (precision * recall) / (precision + recall)
