"""
Agent API endpoints.

ENDPOINTS:
  POST /api/v1/agent/ask   → Run the agent on a question
  GET  /api/v1/agent/tools  → List available tools
"""

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import CurrentUser, limit_user_work
from app.api.errors import stream_with_errors
from app.core.agent.builtin_tools import create_tool_registry
from app.core.database import get_session
from app.middleware.rate_limit import check_daily_query_ip_limit
from app.schemas.agent import AgentResponse, ToolInfoSchema, ToolParameterSchema
from app.schemas.chat import ChatRequest
from app.services.agent_service import AgentService

router = APIRouter()


@router.post(
    "/ask",
    dependencies=[Depends(limit_user_work)],
    response_model=AgentResponse,
    summary="Ask the Rio Agent",
    description=(
        "Ask a question using the AI agent. The agent can use tools "
        "to search documents, perform calculations, compare data, "
        "and reason through multi-step problems."
    ),
    responses={
        200: {
            "description": "Agent execution result with trace, or SSE stream if stream=true",
            "content": {
                "application/json": {
                    "schema": {"$ref": "#/components/schemas/AgentResponse"}
                },
                "text/event-stream": {"schema": {"type": "string"}},
            },
        }
    },
)
async def agent_ask(
    request: ChatRequest,
    http_request: Request,
    user: CurrentUser = None,
    db: AsyncSession = Depends(get_session),
) -> AgentResponse | StreamingResponse:
    """
    Ask the agent a question.

    The agent will:
    1. Analyze the question
    2. Decide which tools to use
    3. Execute a multi-step reasoning chain
    4. Return the answer with full execution trace

    STREAMING:
    Set stream=true for real-time tool execution visibility:
      data: {"type": "step_start", "step": 1}
      data: {"type": "tool_call", "tool": "search_documents", "args": {...}}
      data: {"type": "tool_result", "tool": "search_documents", "result": "..."}
      data: {"type": "token", "content": "Based on..."}
      data: {"type": "done", "steps": 3, "tokens": 4500}
    """
    await check_daily_query_ip_limit(http_request)
    service = AgentService(db)

    if request.stream:
        return StreamingResponse(
            stream_with_errors(
                service.run_stream(
                    question=request.question,
                    user_id=user.id,
                    tenant_id=user.tenant_id,
                    conversation_id=request.conversation_id,
                )
            ),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    result = await service.run(
        question=request.question,
        user_id=user.id,
        tenant_id=user.tenant_id,
        conversation_id=request.conversation_id,
    )
    return result


@router.get(
    "/tools",
    response_model=list[ToolInfoSchema],
    summary="List available agent tools",
)
async def list_tools(
    user: CurrentUser = None,
    db: AsyncSession = Depends(get_session),
) -> list[ToolInfoSchema]:
    """List all tools available to the agent."""
    registry = create_tool_registry(db, user.tenant_id)
    return [
        ToolInfoSchema(
            name=tool.name,
            description=tool.description,
            parameters=[
                ToolParameterSchema(
                    name=p.name,
                    type=p.type,
                    description=p.description,
                    required=p.required,
                )
                for p in tool.parameters
            ],
        )
        for tool in registry.list_tools()
    ]
