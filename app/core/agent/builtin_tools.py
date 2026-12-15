"""
Built-in tools for the Rio agent.

These tools give the agent capabilities beyond simple Q&A:
  - search_documents: Find relevant information
  - calculate: Do math
  - summarize_document: Get an overview of a document
  - list_documents: See what documents are available
  - get_document_info: Get metadata about a specific document
  - compare: Compare two pieces of information
"""

import ast
import logging
import math
import operator
from collections.abc import Callable
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.agent.tools import Tool, ToolParameter
from app.core.agent.registry import ToolRegistry
from app.services.document_service import DocumentService
from app.services.search_service import SearchService

logger = logging.getLogger(__name__)

ARITHMETIC = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}
MATH_FUNCTIONS: dict[str, Callable[..., int | float]] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": sum,
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "ceil": math.ceil,
    "floor": math.floor,
}
MATH_CONSTANTS = {"pi": math.pi, "e": math.e}


def _bounded_power(base: int | float, exponent: int | float) -> int | float:
    if abs(exponent) > 100:
        raise ValueError("Exponent is too large")
    return operator.pow(base, exponent)


def calculate_expression(expression: str) -> int | float:
    """Evaluate bounded arithmetic using only the allowed syntax and functions."""
    if len(expression) > 256:
        raise ValueError("Expression is too long")
    root = ast.parse(expression.strip(), mode="eval")
    if sum(1 for _ in ast.walk(root)) > 64:
        raise ValueError("Expression is too complex")

    def number(node: ast.expr) -> int | float:
        match node:
            case ast.Constant(value=int() | float() as value) if type(value) in (
                int,
                float,
            ):
                result = value
            case ast.Name(id=name) if name in MATH_CONSTANTS:
                result = MATH_CONSTANTS[name]
            case ast.UnaryOp(op=ast.UAdd(), operand=value):
                result = number(value)
            case ast.UnaryOp(op=ast.USub(), operand=value):
                result = -number(value)
            case ast.BinOp(left=left, op=ast.Pow(), right=right):
                result = _bounded_power(number(left), number(right))
            case ast.BinOp(left=left, op=op, right=right) if type(op) in ARITHMETIC:
                result = ARITHMETIC[type(op)](number(left), number(right))
            case ast.Call(func=ast.Name(id="pow"), args=[base, exponent], keywords=[]):
                result = _bounded_power(number(base), number(exponent))
            case ast.Call(func=ast.Name(id=name), args=args, keywords=[]) if (
                name in MATH_FUNCTIONS
            ):
                arguments = [
                    (
                        tuple(number(item) for item in arg.elts)
                        if isinstance(arg, ast.Tuple)
                        else number(arg)
                    )
                    for arg in args
                ]
                result = MATH_FUNCTIONS[name](*arguments)
            case _:
                raise ValueError("Unsupported arithmetic expression")
        if type(result) not in (int, float) or not -1e100 <= result <= 1e100:
            raise ValueError("Result is outside the supported numeric range")
        return result

    return number(root.body)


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

    registry.register(
        Tool(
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
        )
    )

    # ─── Tool 2: Calculate ────────────────────────────────
    async def calculate(expression: str) -> str:
        try:
            return f"Result: {calculate_expression(expression)}"
        except (ArithmeticError, SyntaxError, TypeError, ValueError) as exc:
            return f"Calculation error: {exc}"

    registry.register(
        Tool(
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
        )
    )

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

    registry.register(
        Tool(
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
        )
    )

    # ─── Tool 4: List Documents ───────────────────────────
    async def list_documents() -> str:
        """List all documents available in the knowledge base."""
        documents = await DocumentService(db).list_documents(
            tenant_id=tenant_id, page_size=50
        )
        if not documents.items:
            return "No documents have been uploaded yet."

        formatted = []
        for doc in documents.items:
            size_mb = doc.file_size / (1024 * 1024) if doc.file_size else 0
            formatted.append(
                f"• {doc.title or doc.filename} "
                f"({doc.mime_type}, {size_mb:.1f}MB, "
                f"v{doc.current_version})"
            )

        count = str(documents.total)
        if documents.total > len(documents.items):
            count += f", showing the {len(documents.items)} most recent"
        return f"Available documents ({count}):\n" + "\n".join(formatted)

    registry.register(
        Tool(
            name="list_documents",
            description=(
                "List all documents available in the knowledge base. "
                "Use this when the user asks 'what documents do I have?' "
                "or when you need to know what information sources are available. "
                "Returns document titles, types, sizes, and versions."
            ),
            parameters=[],
            handler=list_documents,
        )
    )

    # ─── Tool 5: Compare ─────────────────────────────────
    async def compare_search(
        topic_a: str,
        topic_b: str,
    ) -> str:
        """Search for two topics to enable comparison."""
        results_a = await search_service.semantic_search(
            query=topic_a,
            tenant_id=tenant_id,
            limit=5,
        )
        results_b = await search_service.semantic_search(
            query=topic_b,
            tenant_id=tenant_id,
            limit=5,
        )

        section_a = "No results found."
        if results_a.results:
            section_a = "\n".join(
                f"  [{i}] {r.content[:300]}" for i, r in enumerate(results_a.results, 1)
            )

        section_b = "No results found."
        if results_b.results:
            section_b = "\n".join(
                f"  [{i+len(results_a.results)}] {r.content[:300]}"
                for i, r in enumerate(results_b.results, 1)
            )

        return f"=== {topic_a} ===\n{section_a}\n\n" f"=== {topic_b} ===\n{section_b}"

    registry.register(
        Tool(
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
        )
    )

    return registry
