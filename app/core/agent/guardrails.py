"""
Agent guardrails — safety limits for the agent loop.

WITHOUT GUARDRAILS:
  Agent enters infinite tool-calling loop → costs $100+
  Agent calls destructive tool → deletes data
  Agent generates harmful content → liability

WITH GUARDRAILS:
  Max 10 steps → guaranteed termination
  Token budget → cost cap per query
  Tool allowlist → only safe operations
  Output filtering → catch harmful content
"""

import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class AgentGuardrails:
    """Configuration for agent safety limits."""
    
    # Step limits
    max_steps: int = 10              # Maximum tool-calling iterations
    max_parallel_calls: int = 5      # Max parallel tool calls per step
    
    # Token limits
    max_total_tokens: int = 50_000   # Total tokens for entire interaction
    max_input_tokens_per_step: int = 10_000
    
    # Time limits
    max_execution_seconds: int = 60  # Total wall-clock time
    max_tool_execution_seconds: int = 15  # Per-tool timeout
    
    # Cost limits
    max_cost_usd: float = 0.50      # Maximum cost per query
    
    # Tool restrictions
    allow_destructive_tools: bool = False
    allowed_tools: list[str] | None = None  # None = all non-destructive
    
    def check_step_limit(self, current_step: int) -> bool:
        """Check if we've exceeded the step limit."""
        if current_step >= self.max_steps:
            logger.warning(f"Agent hit step limit ({self.max_steps})")
            return False
        return True
    
    def check_token_budget(self, total_tokens: int) -> bool:
        """Check if we've exceeded the token budget."""
        if total_tokens >= self.max_total_tokens:
            logger.warning(f"Agent hit token limit ({total_tokens}/{self.max_total_tokens})")
            return False
        return True
    
    def check_cost_budget(self, total_cost: float) -> bool:
        """Check if we've exceeded the cost budget."""
        if total_cost >= self.max_cost_usd:
            logger.warning(f"Agent hit cost limit (${total_cost:.4f}/${self.max_cost_usd:.2f})")
            return False
        return True
    
    def is_tool_allowed(self, tool_name: str, is_destructive: bool) -> bool:
        """Check if a tool is allowed to be executed."""
        if is_destructive and not self.allow_destructive_tools:
            logger.warning(f"Blocked destructive tool: {tool_name}")
            return False
        
        if self.allowed_tools is not None and tool_name not in self.allowed_tools:
            logger.warning(f"Tool '{tool_name}' not in allowlist")
            return False
        
        return True
