"""
Query router — selects the appropriate RAG strategy based on query type.

THE ROUTER IS THE CONDUCTOR:
It doesn't play any instruments, but it tells each musician
(classifier, rewriter, search, compressor) when and how to play.

ROUTING TABLE:
  Query Type      → Pipeline Configuration
  ─────────────     ─────────────────────────
  conversational  → Direct response (no retrieval)
  meta            → Database query
  factual         → Rewrite → Search(top-3) → LLM
  analytical      → Rewrite → Multi-query → Search(top-8) → Compress → LLM
  comparison      → Rewrite → Multi-entity search → LLM
  summarization   → Search(top-10) → LLM with summary prompt
"""

import logging
from dataclasses import dataclass, field

from app.config import get_settings
from app.core.llm import OpenAIClient
from app.core.llm.base import LLMMessage
from app.core.query_intelligence.classifier import (
    QueryClassification,
    QueryType,
    classify_query,
    classify_query_llm,
)
from app.core.query_intelligence.rewriter import QueryRewriter
from app.core.query_intelligence.hyde import HyDEGenerator
from app.core.query_intelligence.multi_query import MultiQueryGenerator
from app.core.query_intelligence.trace import ProcessingTrace

logger = logging.getLogger(__name__)


@dataclass
class QueryPlan:
    """
    Execution plan for a query.

    The router creates this plan, and the RAG service executes it.
    """

    original_query: str
    rewritten_query: str
    classification: QueryClassification
    search_queries: list[str] = field(default_factory=list)
    use_hyde: bool = False
    use_compression: bool = False
    use_multi_query: bool = False
    use_rerank: bool = False
    skip_retrieval: bool = False
    num_chunks: int = 5
    temperature: float = 0.1
    direct_response: str | None = None  # For conversational queries
    trace: ProcessingTrace = field(default_factory=ProcessingTrace)


class QueryRouter:
    """
    Routes queries to the appropriate RAG strategy.

    USAGE:
        router = QueryRouter()
        plan = await router.plan(query, chat_history)
        # Then execute the plan in the RAG service
    """

    def __init__(self):
        self.rewriter = QueryRewriter()
        self.hyde_generator = HyDEGenerator()
        self.multi_query_gen = MultiQueryGenerator()
        self.classifier_llm = OpenAIClient(model=get_settings().classifier_llm_model)

    async def plan(
        self,
        query: str,
        chat_history: list[LLMMessage] | None = None,
    ) -> QueryPlan:
        """
        Analyze a query and create an execution plan.

        Steps:
        1. Classify the query
        2. Decide which techniques to apply
        3. Rewrite if needed
        4. Generate search queries
        5. Return the plan
        """
        # ─── Step 1: Classify ─────────────────────────────────
        trace = ProcessingTrace()
        with trace.step("classify_query", method="rule_based_patterns") as step:
            classification = classify_query(query)
            step.details = {
                "query_type": classification.query_type.value,
                "confidence": classification.confidence,
                "reason": classification.reasoning,
            }

        settings = get_settings()
        if (
            settings.classifier_llm_fallback
            and classification.confidence < settings.classifier_llm_threshold
        ):
            classification = await self._classify_with_llm(query, classification, trace)

        logger.info(
            f"Query classified: type={classification.query_type.value}, "
            f"confidence={classification.confidence}"
        )

        # ─── Step 2: Handle non-retrieval types ───────────────
        if classification.query_type == QueryType.CONVERSATIONAL:
            return QueryPlan(
                original_query=query,
                rewritten_query=query,
                classification=classification,
                skip_retrieval=True,
                trace=trace,
                direct_response=self._get_conversational_response(query),
            )

        if classification.query_type == QueryType.META:
            return QueryPlan(
                original_query=query,
                rewritten_query=query,
                classification=classification,
                skip_retrieval=True,
                trace=trace,
                # Meta queries handled by the RAG service via DB
            )

        # ─── Step 3: Rewrite query ────────────────────────────
        with trace.step("rewrite_query", method="llm_rewrite") as step:
            if not self.rewriter.needs_rewrite(query, chat_history):
                step.status = "skipped"
            rewritten = await self.rewriter.rewrite(query, chat_history)
            step.details = {
                "changed": rewritten != query,
                "rewritten_query": rewritten,
            }

        # ─── Step 4: Build plan based on type ─────────────────
        plan = QueryPlan(
            original_query=query,
            rewritten_query=rewritten,
            classification=classification,
            search_queries=[rewritten],
            num_chunks=classification.suggested_chunks,
            temperature=classification.suggested_temperature,
            use_rerank=get_settings().rerank_enabled,
            trace=trace,
        )

        if classification.query_type == QueryType.ANALYTICAL:
            # Analytical: multi-query for broader coverage + compression
            plan.use_multi_query = True
            plan.use_compression = True
            plan.search_queries = await self._expand_query(rewritten, trace)

        elif classification.query_type == QueryType.COMPARISON:
            # Comparison: multi-query for different entities
            plan.use_multi_query = True
            plan.search_queries = await self._expand_query(rewritten, trace)

        elif classification.query_type == QueryType.SUMMARIZATION:
            # Summary: broad retrieval, no compression (need full context)
            plan.num_chunks = 10

        elif classification.query_type == QueryType.FACTUAL:
            # Factual: simple search, maybe HyDE for vague queries
            if len(query.split()) < 6:  # Short queries benefit from HyDE
                plan.use_hyde = True

        return plan

    async def _classify_with_llm(
        self,
        query: str,
        rule_based: QueryClassification,
        trace: ProcessingTrace,
    ) -> QueryClassification:
        """Ask the LLM to classify; keep the rule-based result if it fails."""
        with trace.step("classify_query", method="llm_classifier") as step:
            step.details = {
                "rule_based_type": rule_based.query_type.value,
                "rule_based_confidence": rule_based.confidence,
            }
            try:
                classification = await classify_query_llm(query, self.classifier_llm)
            except Exception as exc:
                logger.warning(
                    "LLM classification failed, keeping rule-based result", exc_info=True
                )
                step.status = "fallback"
                step.details["error"] = type(exc).__name__
                return rule_based

            step.details |= {
                "query_type": classification.query_type.value,
                "confidence": classification.confidence,
                "reason": classification.reasoning,
            }
        return classification

    async def _expand_query(self, query: str, trace: ProcessingTrace) -> list[str]:
        """Return the query and alternative phrasings of it."""
        with trace.step("expand_query", method="multi_query") as step:
            queries = await self.multi_query_gen.generate_queries(query, num_queries=3)
            if len(queries) == 1:
                # No usable alternatives came back, so only the query is searched
                step.status = "fallback"
            step.details = {"search_queries": queries}
        return queries

    def _get_conversational_response(self, query: str) -> str:
        """Generate a friendly response for conversational queries."""
        query_lower = query.lower().strip()

        if any(g in query_lower for g in ["hello", "hi", "hey"]):
            return (
                "Hello! I'm Rio AI, your knowledge assistant. "
                "I can help you find information in your documents. "
                "What would you like to know?"
            )
        elif any(g in query_lower for g in ["thank", "thanks", "thx"]):
            return (
                "You're welcome! Let me know if you have any other questions about your documents."
            )
        elif any(g in query_lower for g in ["bye", "goodbye"]):
            return "Goodbye! Feel free to come back anytime you need help with your documents."
        else:
            return (
                "I'm here to help you find information in your documents. "
                "Feel free to ask me any question!"
            )
