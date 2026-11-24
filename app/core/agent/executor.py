"""
Agent executor — the brain of the Cognix agent.

This is the ReAct loop implementation:
1. Send messages + tools to LLM
2. If LLM returns tool_calls → execute them
3. Add results to messages
4. Repeat until LLM responds with text (or guardrails trigger)

THE EXECUTOR IS THE MOST CRITICAL CODE IN THE AGENT.
Every step costs money and time. Every decision matters.
"""

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

from openai import AsyncOpenAI

from app.config import get_settings
from app.core.agent.guardrails import AgentGuardrails
from app.core.agent.registry import ToolRegistry
from app.core.observability import trace_openai_call

settings = get_settings()
logger = logging.getLogger(__name__)


@dataclass
class AgentStep:
    """Record of one step in the agent's reasoning."""
    step_number: int
    action: str            # "think", "tool_call", "answer"
    tool_name: str | None = None
    tool_input: dict | None = None
    tool_output: str | None = None
    thought: str | None = None
    tokens_used: int = 0
    duration_ms: float = 0


@dataclass
class AgentResult:
    """Final result from the agent."""
    answer: str
    steps: list[AgentStep] = field(default_factory=list)
    total_steps: int = 0
    total_tokens: int = 0
    total_cost: float = 0.0
    total_duration_ms: float = 0
    was_truncated: bool = False     # Hit guardrail limit


AGENT_SYSTEM_PROMPT = """You are Cognix AI, an intelligent knowledge assistant with access to tools.

## Your Capabilities
You can search documents, perform calculations, compare information, and more using the tools provided.

## How to Work
1. **Think step by step.** For complex questions, break them into smaller sub-questions.
2. **Use tools to gather information.** Don't guess — search for the data.
3. **Verify before answering.** If a calculation is needed, use the calculate tool.
4. **Cite your sources.** Always reference which documents provided the information.

## Rules
- ONLY use information from tool results. Never fabricate data.
- If tools return no results, say so honestly.
- For calculations, ALWAYS use the calculate tool. Do not do math in your head.
- After gathering enough information, provide a clear, comprehensive answer.
- Cite sources using [1], [2], etc.

## When to Stop Using Tools
Stop calling tools when you have enough information to fully answer the question.
Do not search for the same thing twice.
Do not make unnecessary tool calls."""


class AgentExecutor:
    """
    Executes the ReAct agent loop.
    
    USAGE:
        executor = AgentExecutor(registry, guardrails)
        result = await executor.run(question, chat_history)
    """
    
    def __init__(
        self,
        registry: ToolRegistry,
        guardrails: AgentGuardrails | None = None,
    ):
        self.registry = registry
        self.guardrails = guardrails or AgentGuardrails()
        self.client = AsyncOpenAI(api_key=settings.openai_api_key)
    
    async def run(
        self,
        question: str,
        chat_history: list[dict] | None = None,
    ) -> AgentResult:
        """
        Run the agent loop until completion or guardrail trigger.
        
        This is the main entry point for the agent.
        """
        start_time = time.time()
        
        # Build initial messages
        messages: list[dict] = [
            {"role": "system", "content": AGENT_SYSTEM_PROMPT},
        ]
        
        if chat_history:
            messages.extend(chat_history)
        
        messages.append({"role": "user", "content": question})
        
        # Get tools in OpenAI format
        tools = self.registry.get_openai_schemas()
        
        steps: list[AgentStep] = []
        total_tokens = 0
        total_cost = 0.0
        step_count = 0
        was_truncated = False
        
        # ─── Agent Loop ──────────────────────────────────────
        while True:
            step_count += 1
            step_start = time.time()
            
            # Check guardrails
            if not self.guardrails.check_step_limit(step_count):
                was_truncated = True
                break
            
            if not self.guardrails.check_token_budget(total_tokens):
                was_truncated = True
                break
            
            if not self.guardrails.check_cost_budget(total_cost):
                was_truncated = True
                break
            
            # Check time limit
            elapsed = time.time() - start_time
            if elapsed > self.guardrails.max_execution_seconds:
                was_truncated = True
                logger.warning("Agent hit time limit")
                break
            
            # ─── Call LLM ─────────────────────────────────────
            try:
                response = await trace_openai_call(
                    "openai.agent.completions", "LLM", settings.llm_model,
                    self.client.chat.completions.create(
                        model=settings.llm_model,
                        messages=messages,
                        tools=tools if tools else None,
                        tool_choice="auto",
                        temperature=0.1,
                        max_tokens=settings.llm_max_tokens,
                    ),
                )
            except Exception as e:
                logger.error(f"Agent LLM call failed: {e}")
                steps.append(AgentStep(
                    step_number=step_count,
                    action="error",
                    thought=f"LLM call failed: {str(e)}",
                ))
                break
            
            # Track usage
            usage = response.usage
            if usage:
                step_tokens = usage.total_tokens
                total_tokens += step_tokens
                # Estimate cost (GPT-4o pricing)
                total_cost += (
                    usage.prompt_tokens * 2.50 / 1_000_000 +
                    usage.completion_tokens * 10.00 / 1_000_000
                )
            
            message = response.choices[0].message
            step_duration = (time.time() - step_start) * 1000
            
            # ─── Check if LLM wants to use tools ──────────────
            if message.tool_calls:
                # Add the assistant's message (with tool calls) to history
                messages.append({
                    "role": "assistant",
                    "content": message.content,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in message.tool_calls
                    ],
                })
                
                # Execute each tool call (potentially in parallel)
                tool_tasks = []
                for tool_call in message.tool_calls:
                    tool_tasks.append(
                        self._execute_tool_call(tool_call, step_count)
                    )
                
                tool_results = await asyncio.gather(*tool_tasks)
                
                # Add results to messages and steps
                for tool_call, (result, step) in zip(
                    message.tool_calls, tool_results
                ):
                    step.duration_ms = step_duration
                    step.tokens_used = step_tokens if usage else 0
                    steps.append(step)
                    
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": result,
                    })
            
            else:
                # ─── LLM responded with text — we're done! ────
                steps.append(AgentStep(
                    step_number=step_count,
                    action="answer",
                    thought=message.content,
                    tokens_used=step_tokens if usage else 0,
                    duration_ms=step_duration,
                ))
                
                total_duration = (time.time() - start_time) * 1000
                
                return AgentResult(
                    answer=message.content or "I could not generate an answer.",
                    steps=steps,
                    total_steps=step_count,
                    total_tokens=total_tokens,
                    total_cost=total_cost,
                    total_duration_ms=total_duration,
                    was_truncated=False,
                )
        
        # ─── Guardrail triggered — force conclusion ───────────
        # Ask LLM to summarize what it has so far
        messages.append({
            "role": "user",
            "content": (
                "You've reached the maximum number of steps. "
                "Please provide the best answer you can with "
                "the information gathered so far."
            ),
        })
        
        try:
            final_response = await trace_openai_call(
                "openai.agent.completions", "LLM", settings.llm_model,
                self.client.chat.completions.create(
                    model=settings.llm_model,
                    messages=messages,
                    temperature=0.1,
                    max_tokens=settings.llm_max_tokens,
                ),
            )
            answer = final_response.choices[0].message.content or ""
        except Exception:
            answer = "I reached my processing limit. Please try a simpler question."
        
        total_duration = (time.time() - start_time) * 1000
        
        return AgentResult(
            answer=answer,
            steps=steps,
            total_steps=step_count,
            total_tokens=total_tokens,
            total_cost=total_cost,
            total_duration_ms=total_duration,
            was_truncated=was_truncated,
        )
    
    async def _execute_tool_call(
        self,
        tool_call: Any,
        step_number: int,
    ) -> tuple[str, AgentStep]:
        """Execute a single tool call and return the result + step record."""
        tool_name = tool_call.function.name
        
        try:
            arguments = json.loads(tool_call.function.arguments)
        except json.JSONDecodeError:
            return "Error: Invalid arguments", AgentStep(
                step_number=step_number,
                action="tool_error",
                tool_name=tool_name,
                thought="Failed to parse arguments",
            )
        
        # Check guardrails
        tool = self.registry.get(tool_name)
        if tool and not self.guardrails.is_tool_allowed(
            tool_name, tool.is_destructive
        ):
            return f"Error: Tool '{tool_name}' is not allowed.", AgentStep(
                step_number=step_number,
                action="tool_blocked",
                tool_name=tool_name,
                tool_input=arguments,
            )
        
        # Execute
        logger.info(f"Agent step {step_number}: {tool_name}({arguments})")
        result = await self.registry.execute(tool_name, arguments)
        
        return result, AgentStep(
            step_number=step_number,
            action="tool_call",
            tool_name=tool_name,
            tool_input=arguments,
            tool_output=result[:500],  # Truncate for trace
        )
    
    async def run_stream(
        self,
        question: str,
        chat_history: list[dict] | None = None,
    ) -> AsyncIterator[str]:
        """
        Streaming version of the agent loop.
        
        Yields SSE events for each step:
          - step_start: Agent is thinking
          - tool_call: Agent is using a tool
          - tool_result: Tool returned data
          - token: Response text token
          - done: Finished
        """
        start_time = time.time()
        
        messages: list[dict] = [
            {"role": "system", "content": AGENT_SYSTEM_PROMPT},
        ]
        if chat_history:
            messages.extend(chat_history)
        messages.append({"role": "user", "content": question})
        
        tools = self.registry.get_openai_schemas()
        step_count = 0
        total_tokens = 0
        
        while step_count < self.guardrails.max_steps:
            step_count += 1
            
            yield f"data: {json.dumps({'type': 'step_start', 'step': step_count})}\n\n"
            
            try:
                response = await trace_openai_call(
                    "openai.agent.completions", "LLM", settings.llm_model,
                    self.client.chat.completions.create(
                        model=settings.llm_model,
                        messages=messages,
                        tools=tools if tools else None,
                        tool_choice="auto",
                        temperature=0.1,
                        max_tokens=settings.llm_max_tokens,
                    ),
                )
            except Exception as e:
                yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"
                break
            
            if response.usage:
                total_tokens += response.usage.total_tokens
            
            message = response.choices[0].message
            
            if message.tool_calls:
                messages.append({
                    "role": "assistant",
                    "content": message.content,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in message.tool_calls
                    ],
                })
                
                for tool_call in message.tool_calls:
                    tool_name = tool_call.function.name
                    try:
                        args = json.loads(tool_call.function.arguments)
                    except Exception:
                        args = {}
                    
                    yield f"data: {json.dumps({'type': 'tool_call', 'tool': tool_name, 'args': args})}\n\n"
                    
                    result = await self.registry.execute(tool_name, args)
                    
                    yield f"data: {json.dumps({'type': 'tool_result', 'tool': tool_name, 'result': result[:200]})}\n\n"
                    
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": result,
                    })
            else:
                # Final answer — stream it
                # For now, send the complete answer (streaming the final step
                # would require an additional streaming LLM call)
                answer = message.content or ""
                
                # Send in chunks to simulate streaming
                words = answer.split(' ')
                for i in range(0, len(words), 3):
                    chunk = ' '.join(words[i:i+3])
                    if i > 0:
                        chunk = ' ' + chunk
                    yield f"data: {json.dumps({'type': 'token', 'content': chunk})}\n\n"
                    await asyncio.sleep(0.02)
                
                total_duration = (time.time() - start_time) * 1000
                yield f"data: {json.dumps({'type': 'done', 'steps': step_count, 'tokens': total_tokens, 'duration_ms': round(total_duration, 2)})}\n\n"
                return
        
        yield f"data: {json.dumps({'type': 'done', 'steps': step_count, 'tokens': total_tokens, 'truncated': True})}\n\n"
