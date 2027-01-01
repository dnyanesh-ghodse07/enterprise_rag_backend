"""
Chat API endpoints.

ENDPOINTS:
  POST /api/v1/chat/ask              → Ask a question (complete or streamed)
  GET  /api/v1/chat/conversations     → List user's conversations
  GET  /api/v1/chat/conversations/{id} → Get conversation messages
"""

from app.core.llm.base import DeleteConversationResponse
from uuid import UUID

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import CurrentUser, limit_user_work
from app.api.errors import stream_with_errors
from app.core.database import get_session
from app.middleware.rate_limit import check_daily_query_ip_limit
from app.schemas.chat import ChatRequest, ConversationListItem
from app.services.conversation_service import ConversationService
from app.services.rag_service import RAGService
from app.core.query_intelligence import QueryRouter
from app.core.llm.base import LLMMessage

router = APIRouter()


@router.post(
    "/ask",
    dependencies=[Depends(limit_user_work)],
    summary="Ask Rio AI a question",
    description=(
        "Ask a question about your documents. "
        "Rio searches your knowledge base, retrieves relevant context, "
        "and generates a grounded answer with source citations."
    ),
)
async def ask_question(
    request: ChatRequest,
    http_request: Request,
    user: CurrentUser = None,
    db: AsyncSession = Depends(get_session),
):
    """
    Ask a question and get an answer grounded in your documents.

    MODES:
    - stream=false (default): Returns complete JSON response
    - stream=true: Returns Server-Sent Events (SSE) stream

    EXAMPLE (non-streaming):
    POST /api/v1/chat/ask
    {
        "question": "What was Q4 revenue?",
        "stream": false
    }

    RESPONSE:
    {
        "answer": "According to the Q4 Financial Report (page 7)...",
        "conversation_id": "uuid",
        "sources": [
            {"index": 1, "document_title": "Q4 Report", "page_number": 7}
        ],
        "metadata": {
            "tokens": {"input": 3000, "output": 200, "total": 3200,
                       "cost_estimate_usd": 0.0095},
            "model": "gpt-4o",
            "query_type": "factual",
            "rewritten_query": null,
            "search_type": "hybrid",
            "chunks_retrieved": 3,
            "multi_query_used": false,
            "hyde_used": true,
            "compression_used": false,
            "rerank_used": false,
            "total_time_ms": 2310.5
        }
    }

    EXAMPLE (streaming):
    POST /api/v1/chat/ask
    {
        "question": "What was Q4 revenue?",
        "stream": true
    }

    RESPONSE (SSE):
    data: {"type": "sources", "sources": [...]}
    data: {"type": "token", "content": "According"}
    data: {"type": "token", "content": " to"}
    data: {"type": "token", "content": " the"}
    ...
    data: {"type": "done", "conversation_id": "uuid", "metadata": {...}}
    """
    await check_daily_query_ip_limit(http_request)
    rag = RAGService(db)

    if request.stream:
        # ─── Streaming mode ──────────────────────────────────
        return StreamingResponse(
            stream_with_errors(
                rag.ask_stream(
                    question=request.question,
                    user_id=user.id,
                    tenant_id=user.tenant_id,
                    conversation_id=request.conversation_id,
                    document_ids=request.document_ids,
                )
            ),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",  # Disable nginx buffering
            },
        )

    # ─── Complete mode ────────────────────────────────────────
    result = await rag.ask(
        question=request.question,
        user_id=user.id,
        tenant_id=user.tenant_id,
        conversation_id=request.conversation_id,
        document_ids=request.document_ids,
    )

    return result


@router.get(
    "/conversations",
    response_model=list[ConversationListItem],
    summary="List conversations",
)
async def list_conversations(
    limit: int = 20,
    offset: int = 0,
    user: CurrentUser = None,
    db: AsyncSession = Depends(get_session),
) -> list[ConversationListItem]:
    """List the current user's conversations, most recent first."""
    service = ConversationService(db)
    conversations = await service.list_conversations(
        user_id=user.id,
        tenant_id=user.tenant_id,
        limit=limit,
        offset=offset,
    )
    return [ConversationListItem(**conv) for conv in conversations]


@router.get(
    "/conversations/{conversation_id}",
    summary="Get conversation messages",
)
async def get_conversation(
    conversation_id: UUID,
    user: CurrentUser = None,
    db: AsyncSession = Depends(get_session),
) -> list[dict]:
    """Get all messages in a conversation."""
    service = ConversationService(db)
    return await service.get_conversation_messages(
        conversation_id=conversation_id,
        user_id=user.id,
        tenant_id=user.tenant_id,
    )


@router.delete(
    "/conversations/{conversation_id}",
    summary="Delete conversation",
)
async def delete_conversation(
    conversation_id: UUID,
    user: CurrentUser = None,
    db: AsyncSession = Depends(get_session),
) -> DeleteConversationResponse:
    """Delete a conversation."""
    service = ConversationService(db)
    return await service.delete_conversation(
        conversation_id=conversation_id,
        user_id=user.id,
        tenant_id=user.tenant_id,
    )


@router.post(
    "/analyze-query",
    dependencies=[Depends(limit_user_work)],
    summary="Analyze a query without executing it",
    description="Returns the query plan: classification, rewrite, strategy.",
)
async def analyze_query(
    request: ChatRequest,
    http_request: Request,
    user: CurrentUser = None,
) -> dict:
    """
    Analyze a query and return the execution plan WITHOUT running it.

    Useful for:
    - Debugging why a query produces bad results
    - Understanding the query intelligence pipeline
    - Testing different query phrasings
    """
    await check_daily_query_ip_limit(http_request)
    router = QueryRouter()

    # Simulate chat history if conversation_id provided
    chat_history: list[LLMMessage] = []

    plan = await router.plan(request.question, chat_history)

    return {
        "original_query": plan.original_query,
        "rewritten_query": plan.rewritten_query,
        "classification": {
            "type": plan.classification.query_type.value,
            "confidence": plan.classification.confidence,
            "reasoning": plan.classification.reasoning,
        },
        "strategy": {
            "skip_retrieval": plan.skip_retrieval,
            "num_chunks": plan.num_chunks,
            "temperature": plan.temperature,
            "use_multi_query": plan.use_multi_query,
            "use_hyde": plan.use_hyde,
            "use_compression": plan.use_compression,
            "search_queries": plan.search_queries,
        },
    }
