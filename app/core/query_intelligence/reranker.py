"""
Reranking — reorder retrieved chunks by how well each one answers the query.

PROBLEM:
Vector search embeds the question and each chunk separately, and keyword
search only counts shared words. Neither reads the question and the chunk
together, and results merged from several searches are ordered only by
position (see _merge_by_rank in rag_service).

SOLUTION:
A cross-encoder reads each (query, chunk) pair in one pass and returns a
relevance score. It is too slow to run over a whole collection, so retrieval
fetches a larger candidate pool cheaply and the cross-encoder picks the best.

TRADE-OFF:
  ✅ Better top-k, comparable scores across merged searches
  ✅ Runs locally (ONNX): no API key, document text stays in-process
  ❌ CPU work in the API process (~50-200 ms for 30 chunks)
  ❌ Model files (~90 MB) must be downloaded or baked into the image
"""

import asyncio
import math
import threading
from dataclasses import replace
from functools import lru_cache
from typing import TYPE_CHECKING, Protocol

from app.config import get_settings
from app.core.vector_store.schemas import SearchResult

if TYPE_CHECKING:
    from fastembed.rerank.cross_encoder import TextCrossEncoder


class Reranker(Protocol):
    """Scores results against a query and returns them best first."""

    model_name: str

    async def rerank(self, query: str, results: list[SearchResult]) -> list[SearchResult]: ...


def _sigmoid(logit: float) -> float:
    """Map a cross-encoder logit to 0-1, so scores read like the other search scores."""
    if logit >= 0:
        return 1 / (1 + math.exp(-logit))
    exp = math.exp(logit)  # Avoids overflow for large negative logits
    return exp / (1 + exp)


class CrossEncoderReranker:
    """Local ONNX cross-encoder, loaded on first use."""

    def __init__(self, model_name: str, cache_dir: str = ""):
        self.model_name = model_name
        self.cache_dir = cache_dir or None
        self._model: "TextCrossEncoder | None" = None
        self._load_lock = threading.Lock()

    def _get_model(self) -> "TextCrossEncoder":
        # Runs in a worker thread; the lock keeps concurrent first calls from loading twice
        with self._load_lock:
            if self._model is None:
                from fastembed.rerank.cross_encoder import TextCrossEncoder

                self._model = TextCrossEncoder(model_name=self.model_name, cache_dir=self.cache_dir)
            return self._model

    def _score(self, query: str, documents: list[str]) -> list[float]:
        return list(self._get_model().rerank(query, documents))

    async def rerank(self, query: str, results: list[SearchResult]) -> list[SearchResult]:
        """Return the results with sigmoid relevance scores, best first."""
        if not results:
            return []

        # CPU-bound: keep it off the event loop, which job workers share
        logits = await asyncio.to_thread(self._score, query, [r.content for r in results])
        if len(logits) != len(results):
            raise RuntimeError(f"Reranker returned {len(logits)} scores for {len(results)} chunks")

        scored = [replace(result, score=_sigmoid(logit)) for result, logit in zip(results, logits)]
        return sorted(scored, key=lambda result: result.score, reverse=True)


@lru_cache
def get_reranker() -> Reranker:
    """Return the process-wide reranker. The model itself loads on first rerank."""
    settings = get_settings()
    return CrossEncoderReranker(settings.rerank_model, settings.rerank_cache_dir)
