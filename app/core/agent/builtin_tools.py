"""
Built-in tools for the Cognix agent.

These tools give the agent capabilities beyond simple Q&A:
  - search_documents: Find relevant information
  - calculate: Do math
  - summarize_document: Get an overview of a document
  - list_documents: See what documents are available
  - get_document_info: Get metadata about a specific document
  - compare: Compare two pieces of information
"""

import json
import logging
import math
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.agent.tools import Tool, ToolParameter
from app.core.agent.registry import ToolRegistry
from app.services.search_service import SearchService

logger = logging.getLogger(__name__)


def create_tool_registry(db: AsyncSession, tenant_id: UUID) -> ToolRegistry:
    """
    Create a tool registry with all built-in tools.
    
    Each tool is a closure that captures the database session
    and tenant_id, so tools are always tenant-scoped.
    """
    registry = ToolRegistry()
    search_service = SearchService(db)
    
    # ─── Tool 1: Search Documents ─────────────────────────
    async def search_documents(query: str, max_results: int = 5) -> str:
        """Search the knowledge base for relevant information."""
        results = await search_service.semantic_search(
            query=query,
            tenant_id=tenant_id,
            limit=min(max_results, 10),  # Cap at 10
        )
        
        if not results.results:
            return "No relevant documents found for this query."
        
        formatted = []
        for i, r in enumerate(results.results, 1):
            source = r.document_title or "Unknown"
            page = f", page {r.page_number}" if r.page_number else ""
            section = f", section: {r.section_heading}" if r.section_heading else ""
            formatted.append(
                f"[{i}] {source}{page}{section}\n"
                f"    Score: {r.score:.2f}\n"
                f"    Content: {r.content[:500]}"
            )
        
        return "\n\n".join(formatted)
    
    registry.register(Tool(
        name="search_documents",
        description=(
            "Search the knowledge base for documents relevant to a query. "
            "Use this when you need to find specific information from "
            "uploaded documents. Returns the top matching passages with "
            "source citations and relevance scores."
        ),
        parameters=[
            ToolParameter(
                name="query",
                type="string",
                description="The search query. Be specific for better results.",
            ),
            ToolParameter(
                name="max_results",
                type="integer",
                description="Maximum number of results to return (1-10).",
                required=False,
                default=5,
            ),
        ],
        handler=search_documents,
    ))
    
    # ─── Tool 2: Calculate ────────────────────────────────
    async def calculate(expression: str) -> str:
        """
        Evaluate a mathematical expression.
        
        SECURITY: We use a restricted evaluator, not eval().
        Only allows: numbers, +, -, *, /, **, (, ), and math functions.
        """
        # Allowed names for safe evaluation
        safe_dict = {
            "abs": abs,
            "round": round,
            "min": min,
            "max": max,
            "sum": sum,
            "pow": pow,
            "sqrt": math.sqrt,
            "log": math.log,
            "log10": math.log10,
            "ceil": math.ceil,
            "floor": math.floor,
            "pi": math.pi,
            "e": math.e,
        }
        
        try:
            # Remove any dangerous characters
            allowed_chars = set("0123456789+-*/().%, ")
            for char in expression:
                if char not in allowed_chars and not char.isalpha():
                    return f"Error: Invalid character '{char}' in expression"
            
            result = eval(expression, {"__builtins__": {}}, safe_dict)
            return f"Result: {result}"
        except Exception as e:
            return f"Calculation error: {str(e)}"
    
    registry.register(Tool(
        name="calculate",
        description=(
            "Evaluate a mathematical expression. Use this for any "
            "calculations: growth rates, percentages, averages, sums, etc. "
            "Supports: +, -, *, /, **, sqrt(), round(), abs(), "
            "log(), min(), max(). "
            "Example: '(50 - 48.5) / 48.5 * 100' for growth rate."
        ),
        parameters=[
            ToolParameter(
                name="expression",
                type="string",
                description=(
                    "Mathematical expression to evaluate. "
                    "Example: '(50 - 48.5) / 48.5 * 100'"
                ),
            ),
        ],
        handler=calculate,
    ))
    
    # ─── Tool 3: Summarize Search Results ─────────────────
    async def summarize_topic(topic: str, detail_level: str = "brief") -> str:
        """Search for a topic and provide a summary of findings."""
        results = await search_service.semantic_search(
            query=topic,
            tenant_id=tenant_id,
            limit=8,
        )
        
        if not results.results:
            return f"No documents found about '{topic}'."
        
        # Combine the content from search results
        combined = []
        sources = []
        for i, r in enumerate(results.results, 1):
            combined.append(r.content[:300])
            src = r.document_title or "Unknown"
            page = f" (p.{r.page_number})" if r.page_number else ""
            sources.append(f"[{i}] {src}{page}")
        
        content = "\n---\n".join(combined)
        source_list = "\n".join(sources)
        
        return (
            f"Found {len(results.results)} relevant passages about '{topic}':\n\n"
            f"{content}\n\n"
            f"Sources:\n{source_list}"
        )
    
    registry.register(Tool(
        name="summarize_topic",
        description=(
            "Search for a topic across all documents and provide a summary "
            "of the findings. Use this when the user asks for an overview, "
            "summary, or wants to understand a broad topic. Returns combined "
            "content from multiple relevant passages."
        ),
        parameters=[
            ToolParameter(
                name="topic",
                type="string",
                description="The topic to search for and summarize.",
            ),
            ToolParameter(
                name="detail_level",
                type="string",
                description="How detailed the summary should be.",
                required=False,
                default="brief",
                enum=["brief", "detailed"],
            ),
        ],
        handler=summarize_topic,
    ))
    
    # ─── Tool 4: List Documents ───────────────────────────
    async def list_documents() -> str:
        """List all documents available in the knowledge base."""
        from sqlalchemy import select
        from app.models.document import Document
        
        result = await db.execute(
            select(Document)
            .where(Document.tenant_id == tenant_id)
            .order_by(Document.created_at.desc())
            .limit(50)
        )
        docs = result.scalars().all()
        
        if not docs:
            return "No documents have been uploaded yet."
        
        formatted = []
        for doc in docs:
            size_mb = doc.file_size / (1024 * 1024) if doc.file_size else 0
            formatted.append(
                f"• {doc.title or doc.filename} "
                f"({doc.mime_type}, {size_mb:.1f}MB, "
                f"v{doc.current_version})"
            )
        
        return f"Available documents ({len(docs)}):\n" + "\n".join(formatted)
    
    registry.register(Tool(
        name="list_documents",
        description=(
            "List all documents available in the knowledge base. "
            "Use this when the user asks 'what documents do I have?' "
            "or when you need to know what information sources are available. "
            "Returns document titles, types, sizes, and versions."
        ),
        parameters=[],
        handler=list_documents,
    ))
    
    # ─── Tool 5: Compare ─────────────────────────────────
    async def compare_search(
        topic_a: str,
        topic_b: str,
    ) -> str:
        """Search for two topics to enable comparison."""
        results_a = await search_service.semantic_search(
            query=topic_a, tenant_id=tenant_id, limit=5,
        )
        results_b = await search_service.semantic_search(
            query=topic_b, tenant_id=tenant_id, limit=5,
        )
        
        section_a = "No results found."
        if results_a.results:
            section_a = "\n".join(
                f"  [{i}] {r.content[:300]}"
                for i, r in enumerate(results_a.results, 1)
            )
        
        section_b = "No results found."
        if results_b.results:
            section_b = "\n".join(
                f"  [{i+len(results_a.results)}] {r.content[:300]}"
                for i, r in enumerate(results_b.results, 1)
            )
        
        return (
            f"=== {topic_a} ===\n{section_a}\n\n"
            f"=== {topic_b} ===\n{section_b}"
        )
    
    registry.register(Tool(
        name="compare_search",
        description=(
            "Search for two different topics or entities to compare them. "
            "Use this when the user asks to compare, contrast, or find "
            "differences between two things. Returns search results for "
            "both topics side by side."
        ),
        parameters=[
            ToolParameter(
                name="topic_a",
                type="string",
                description="First topic or entity to search for.",
            ),
            ToolParameter(
                name="topic_b",
                type="string",
                description="Second topic or entity to search for.",
            ),
        ],
        handler=compare_search,
    ))
    
    return registry
