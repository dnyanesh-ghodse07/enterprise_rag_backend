"""
Unit tests for retry logic.

These tests verify:
- Exponential backoff delays are correct
- Retryable vs permanent errors are handled differently
- Max retries are respected
- Jitter adds randomness
"""

import pytest

from app.core.pipeline.retry import (
    RetryPolicy,
    RetryableError,
    PermanentError,
    retry_with_backoff,
)


class TestRetryPolicy:
    """Test retry policy configuration."""
    
    def test_default_values(self):
        """Test default retry policy values."""
        policy = RetryPolicy()
        
        assert policy.max_retries == 3
        assert policy.base_delay == 2.0
        assert policy.max_delay == 60.0
        assert policy.jitter is True
    
    def test_exponential_backoff_without_jitter(self):
        """Test delay calculation without jitter."""
        policy = RetryPolicy(base_delay=1.0, jitter=False)
        
        assert policy.calculate_delay(0) == 1.0   # 1 × 2^0 = 1
        assert policy.calculate_delay(1) == 2.0   # 1 × 2^1 = 2
        assert policy.calculate_delay(2) == 4.0   # 1 × 2^2 = 4
        assert policy.calculate_delay(3) == 8.0   # 1 × 2^3 = 8
    
    def test_max_delay_cap(self):
        """Test that delay is capped at max_delay."""
        policy = RetryPolicy(
            base_delay=1.0,
            max_delay=10.0,
            jitter=False,
        )
        
        # 2^10 = 1024, should be capped at 10
        assert policy.calculate_delay(10) == 10.0
    
    def test_jitter_adds_randomness(self):
        """Test that jitter produces different delays."""
        policy = RetryPolicy(base_delay=2.0, jitter=True)
        
        delays = [policy.calculate_delay(1) for _ in range(20)]
        unique_delays = set(delays)
        
        # With jitter, we should get different values
        assert len(unique_delays) > 1, "Jitter should produce varied delays"


class TestRetryWithBackoff:
    """Test the retry_with_backoff function."""
    
    @pytest.mark.asyncio
    async def test_success_first_try(self):
        """Test that successful calls return immediately."""
        call_count = 0
        
        async def succeeding_func():
            nonlocal call_count
            call_count += 1
            return "success"
        
        result = await retry_with_backoff(
            succeeding_func,
            policy=RetryPolicy(max_retries=3),
            operation_name="test",
        )
        
        assert result == "success"
        assert call_count == 1
    
    @pytest.mark.asyncio
    async def test_retry_then_succeed(self):
        """Test retry on failure then success."""
        call_count = 0
        
        async def failing_then_succeeding():
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise Exception("Temporary failure")
            return "success"
        
        result = await retry_with_backoff(
            failing_then_succeeding,
            policy=RetryPolicy(max_retries=3, base_delay=0.01),
            operation_name="test",
        )
        
        assert result == "success"
        assert call_count == 3
    
    @pytest.mark.asyncio
    async def test_max_retries_exceeded(self):
        """Test that RetryableError is raised after max retries."""
        async def always_failing():
            raise Exception("Always fails")
        
        with pytest.raises(RetryableError):
            await retry_with_backoff(
                always_failing,
                policy=RetryPolicy(max_retries=2, base_delay=0.01),
                operation_name="test",
            )
    
    @pytest.mark.asyncio
    async def test_permanent_error_not_retried(self):
        """Test that PermanentError is raised immediately."""
        call_count = 0
        
        async def permanent_failure():
            nonlocal call_count
            call_count += 1
            raise PermanentError("This is permanent")
        
        with pytest.raises(PermanentError):
            await retry_with_backoff(
                permanent_failure,
                policy=RetryPolicy(max_retries=5),
                operation_name="test",
            )
        
        assert call_count == 1, "PermanentError should not be retried"


class TestGuardrails:
    """Test agent guardrails."""
    
    def test_step_limit(self):
        """Test step limit enforcement."""
        from app.core.agent.guardrails import AgentGuardrails
        
        guardrails = AgentGuardrails(max_steps=5)
        
        assert guardrails.check_step_limit(1) is True
        assert guardrails.check_step_limit(4) is True
        assert guardrails.check_step_limit(5) is False
        assert guardrails.check_step_limit(10) is False
    
    def test_token_budget(self):
        """Test token budget enforcement."""
        from app.core.agent.guardrails import AgentGuardrails
        
        guardrails = AgentGuardrails(max_total_tokens=1000)
        
        assert guardrails.check_token_budget(500) is True
        assert guardrails.check_token_budget(999) is True
        assert guardrails.check_token_budget(1000) is False
        assert guardrails.check_token_budget(1500) is False
    
    def test_destructive_tool_blocked(self):
        """Test that destructive tools are blocked by default."""
        from app.core.agent.guardrails import AgentGuardrails
        
        guardrails = AgentGuardrails(allow_destructive_tools=False)
        
        assert guardrails.is_tool_allowed("search", False) is True
        assert guardrails.is_tool_allowed("delete_document", True) is False
    
    def test_tool_allowlist(self):
        """Test tool allowlist enforcement."""
        from app.core.agent.guardrails import AgentGuardrails
        
        guardrails = AgentGuardrails(
            allowed_tools=["search_documents", "calculate"]
        )
        
        assert guardrails.is_tool_allowed("search_documents", False) is True
        assert guardrails.is_tool_allowed("calculate", False) is True
        assert guardrails.is_tool_allowed("delete_everything", False) is False
