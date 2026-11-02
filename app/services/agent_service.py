"""
Agent service — high-level orchestrator for agentic interactions.

Brings together:
- Tool registry (what the agent can do)
- Agent executor (the reasoning loop)
- Conversation service (memory)
- Guardrails (safety)
"""

import logging
from typing import AsyncIterator
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.agent.builtin_tools import create_tool_registry
from app.core.agent.executor import AgentExecutor
from app.core.agent.guardrails import AgentGuardrails
from app.schemas.agent import AgentMetadata, AgentResponse, AgentStepTrace
from app.services.conversation_service import ConversationService

logger = logging.getLogger(__name__)


class AgentService:
    """
    High-level agent orchestrator.
    
    USAGE:
        service = AgentService(db)
        result = await service.run(
            question="Compare Q3 and Q4 revenue",
            user_id=..., tenant_id=...,
        )
    """
    
    def __init__(self, db: AsyncSession):
        self.db = db
        self.conversation_svc = ConversationService(db)
    
    async def run(
        self,
        question: str,
        user_id: UUID,
        tenant_id: UUID,
        conversation_id: UUID | None = None,
    ) -> AgentResponse:
        """Run the agent and return the result with trace."""
        # Setup
        registry = create_tool_registry(self.db, tenant_id)
        guardrails = AgentGuardrails()
        executor = AgentExecutor(registry, guardrails)
        
        # Load conversation history
        conversation = await self.conversation_svc.get_or_create(
            conversation_id=conversation_id,
            user_id=user_id,
            tenant_id=tenant_id,
        )
        
        history = self.conversation_svc.get_history_as_messages(conversation)
        chat_history = [
            {"role": m.role, "content": m.content} for m in history
        ]
        
        # Run agent
        result = await executor.run(question, chat_history)
        
        # Save to conversation
        await self.conversation_svc.add_message(
            conversation=conversation,
            role="user",
            content=question,
        )
        await self.conversation_svc.add_message(
            conversation=conversation,
            role="assistant",
            content=result.answer,
            sources_used=sum(
                1 for s in result.steps if s.action == "tool_call"
            ),
            model_used="gpt-4o (agent)",
        )
        await self.db.commit()
        
        # Format response
        trace = [
            AgentStepTrace(
                step=s.step_number,
                action=s.action,
                tool=s.tool_name,
                input=s.tool_input,
                output=s.tool_output,
                duration_ms=round(s.duration_ms, 2),
            )
            for s in result.steps
        ]
        
        metadata = AgentMetadata(
            total_steps=result.total_steps,
            total_tokens=result.total_tokens,
            total_cost=round(result.total_cost, 6),
            total_duration_ms=round(result.total_duration_ms, 2),
            was_truncated=result.was_truncated,
            tools_used=[
                s.tool_name for s in result.steps if s.tool_name
            ],
        )

        return AgentResponse(
            answer=result.answer,
            conversation_id=str(conversation.id),
            trace=trace,
            metadata=AgentMetadata(
                total_steps=result.total_steps,
                total_tokens=result.total_tokens,
                total_cost=round(result.total_cost, 6),
                total_duration_ms=round(result.total_duration_ms, 2),
                was_truncated=result.was_truncated,
                tools_used=[
                    s.tool_name for s in result.steps if s.tool_name
                ],
            ),
        )
    
    async def run_stream(
        self,
        question: str,
        user_id: UUID,
        tenant_id: UUID,
        conversation_id: UUID | None = None,
    ) -> AsyncIterator[str]:
        """Streaming version of agent run."""
        registry = create_tool_registry(self.db, tenant_id)
        guardrails = AgentGuardrails()
        executor = AgentExecutor(registry, guardrails)
        
        conversation = await self.conversation_svc.get_or_create(
            conversation_id=conversation_id,
            user_id=user_id,
            tenant_id=tenant_id,
        )
        
        history = self.conversation_svc.get_history_as_messages(conversation)
        chat_history = [
            {"role": m.role, "content": m.content} for m in history
        ]
        
        full_answer = []
        
        async for event in executor.run_stream(question, chat_history):
            yield event
            
            # Capture answer tokens for saving
            if '"type": "token"' in event:
                import json
                try:
                    data = json.loads(event.replace("data: ", "").strip())
                    if data.get("type") == "token":
                        full_answer.append(data.get("content", ""))
                except Exception:
                    pass
        
        # Save to conversation
        answer_text = "".join(full_answer)
        if answer_text:
            await self.conversation_svc.add_message(
                conversation=conversation, role="user", content=question,
            )
            await self.conversation_svc.add_message(
                conversation=conversation, role="assistant",
                content=answer_text, model_used="gpt-4o (agent)",
            )
            await self.db.commit()
