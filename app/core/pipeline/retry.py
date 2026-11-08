"""
Retry logic with exponential backoff and jitter.

EXPONENTIAL BACKOFF:
  Delay = base_delay × 2^attempt
  Attempt 0: 2s
  Attempt 1: 4s
  Attempt 2: 8s
  Attempt 3: 16s (capped at max_delay)

JITTER:
  Add random variation to prevent thundering herd.
  Delay = base_delay × 2^attempt × random(0.5, 1.5)

USAGE:
  retry_policy = RetryPolicy(max_retries=3)
  
  for attempt in retry_policy:
      try:
          result = await openai_embed(texts)
          break
      except RateLimitError:
          await attempt.wait()  # Sleeps with backoff
"""

import asyncio
import logging
import random
from dataclasses import dataclass

logger = logging.getLogger(__name__)


class RetryableError(Exception):
    """Error that should trigger a retry."""
    pass


class PermanentError(Exception):
    """Error that should NOT be retried."""
    pass


@dataclass
class RetryPolicy:
    """Configuration for retry behavior."""
    max_retries: int = 3
    base_delay: float = 2.0      # seconds
    max_delay: float = 60.0      # seconds
    jitter: bool = True           # Add randomness
    
    def calculate_delay(self, attempt: int) -> float:
        """
        Calculate delay for a given attempt number.
        
        Uses exponential backoff with optional jitter.
        """
        delay = self.base_delay * (2 ** attempt)
        delay = min(delay, self.max_delay)
        
        if self.jitter:
            # Random factor between 0.5 and 1.5
            jitter_factor = 0.5 + random.random()
            delay *= jitter_factor
        
        return delay


async def retry_with_backoff(
    func,
    *args,
    policy: RetryPolicy | None = None,
    operation_name: str = "operation",
    **kwargs,
):
    """
    Execute a function with retry and exponential backoff.
    
    Args:
        func: Async function to execute
        policy: Retry configuration
        operation_name: Name for logging
    
    Returns:
        The function's return value
    
    Raises:
        PermanentError: If the error is not retryable
        RetryableError: If all retries are exhausted
    """
    if policy is None:
        policy = RetryPolicy()
    
    last_error = None
    
    for attempt in range(policy.max_retries + 1):
        try:
            return await func(*args, **kwargs)
        
        except PermanentError:
            raise  # Don't retry permanent errors
        
        except Exception as e:
            last_error = e
            
            if attempt >= policy.max_retries:
                logger.error(
                    f"{operation_name} failed after {attempt + 1} attempts: {e}"
                )
                raise RetryableError(
                    f"{operation_name} failed after {policy.max_retries + 1} "
                    f"attempts: {str(e)}"
                ) from e
            
            delay = policy.calculate_delay(attempt)
            logger.warning(
                f"{operation_name} attempt {attempt + 1} failed: {e}. "
                f"Retrying in {delay:.1f}s..."
            )
            await asyncio.sleep(delay)
    
    raise RetryableError(f"{operation_name} failed: {last_error}")
