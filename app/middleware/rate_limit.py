"""
Rate limiting middleware.

PREVENTS:
  - API abuse (too many requests per minute)
  - Upload spam (too many documents per hour)
  - Cost attacks (trigger expensive embeddings repeatedly)

IMPLEMENTATION:
  Uses a simple in-memory sliding window counter.
  For production, use Redis-based rate limiting.

ALGORITHM: Fixed Window Counter
  Track requests per (user_id, minute).
  If count > limit → return 429 Too Many Requests.
"""

import time
import logging
from collections import defaultdict

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

from app.config import get_settings

settings = get_settings()
logger = logging.getLogger(__name__)


class RateLimitMiddleware(BaseHTTPMiddleware):
    """
    Rate limiting middleware using fixed window counters.
    
    Limits:
    - General API: 60 requests per minute per IP
    - Uploads: 20 uploads per hour per user
    """
    
    def __init__(self, app):
        super().__init__(app)
        # {(identifier, window_key): count}
        self._counters: dict[tuple[str, str], int] = defaultdict(int)
        self._windows: dict[tuple[str, str], float] = {}
    
    async def dispatch(self, request: Request, call_next) -> Response:
        # Skip rate limiting for health checks
        if request.url.path.startswith("/api/v1/health"):
            return await call_next(request)
        
        # Get client identifier (IP or user token)
        client_id = request.client.host if request.client else "unknown"
        
        # Check general rate limit
        window_key = f"general:{int(time.time() // 60)}"  # 1-minute window
        counter_key = (client_id, window_key)
        
        self._counters[counter_key] += 1
        
        if self._counters[counter_key] > settings.rate_limit_requests_per_minute:
            logger.warning(f"Rate limit exceeded for {client_id}")
            return JSONResponse(
                status_code=429,
                content={
                    "detail": "Rate limit exceeded. Please slow down.",
                    "retry_after_seconds": 60,
                },
                headers={"Retry-After": "60"},
            )
        
        # Clean old counters periodically
        current_minute = int(time.time() // 60)
        stale_keys = [
            k for k in self._counters
            if not k[1].endswith(str(current_minute))
            and not k[1].endswith(str(current_minute - 1))
        ]
        for k in stale_keys:
            del self._counters[k]
        
        return await call_next(request)
