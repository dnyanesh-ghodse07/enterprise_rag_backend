"""Fixed-window rate limits for IP addresses and authenticated tenants."""

import logging
from ipaddress import IPv6Address, ip_address
from math import ceil
from time import time
from uuid import UUID

from fastapi import HTTPException, Request, Response
from redis.asyncio import Redis
from redis.exceptions import RedisError
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

from app.config import get_settings

settings = get_settings()
logger = logging.getLogger(__name__)
DAILY_QUERY_IP_LIMIT = 10
SECONDS_PER_DAY = 24 * 60 * 60

_INCREMENT = """
local count = redis.call('INCR', KEYS[1])
if count == 1 then
    redis.call('EXPIRE', KEYS[1], ARGV[1])
end
return count
"""


class RateLimiter:
    def __init__(self, redis: Redis | None = None) -> None:
        self.redis = redis
        self._windows: dict[str, tuple[int, dict[str, int]]] = {}

    async def consume(self, bucket: str, identity: str, limit: int, seconds: int) -> int | None:
        now = time()
        window = int(now // seconds)
        retry_after = ceil((window + 1) * seconds - now)
        if self.redis is not None:
            count = await self.redis.eval(
                _INCREMENT, 1, f"cognix:rate:{bucket}:{window}:{identity}", retry_after
            )
        else:
            previous, counters = self._windows.get(bucket, (window, {}))
            if previous != window:
                counters = {}
            count = counters.get(identity, 0) + 1
            counters[identity] = count
            self._windows[bucket] = (window, counters)

        if count == limit + 1:
            logger.warning("Rate limit exceeded for %s", identity)
        return retry_after if count > limit else None


class RateLimitMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next) -> Response:
        health_path = f"{settings.api_prefix}/health"
        path = request.url.path
        if path == health_path or path.startswith(f"{health_path}/"):
            return await call_next(request)

        client_ip = request.client.host if request.client else "unknown"
        limiter: RateLimiter = request.app.state.rate_limiter
        try:
            retry_after = await limiter.consume(
                "ip", client_ip, settings.rate_limit_requests_per_minute, 60
            )
        except RedisError:
            logger.exception("Shared rate limiter unavailable")
            return JSONResponse(status_code=503, content={"detail": "Rate limiter unavailable"})
        if retry_after is None:
            return await call_next(request)

        return JSONResponse(
            status_code=429,
            content={
                "detail": "Rate limit exceeded. Please slow down.",
                "retry_after_seconds": retry_after,
            },
            headers={"Retry-After": str(retry_after)},
        )


async def check_tenant_limit(request: Request, tenant_id: UUID, *, upload: bool = False) -> None:
    bucket, limit, window = (
        ("upload", settings.rate_limit_uploads_per_hour, 3600)
        if upload
        else ("work", settings.rate_limit_ai_requests_per_minute, 60)
    )
    await _enforce_limit(
        request,
        bucket,
        str(tenant_id),
        limit,
        window,
        detail="Tenant rate limit exceeded. Please slow down.",
    )


async def check_daily_query_ip_limit(request: Request) -> None:
    if not settings.daily_query_ip_limit_enabled:
        return

    client_ip = "unknown"
    if request.client is not None:
        try:
            address = ip_address(request.client.host)
        except ValueError:
            # Use a single budget when the ASGI server cannot supply a client IP.
            pass
        else:
            if isinstance(address, IPv6Address) and address.ipv4_mapped is not None:
                address = address.ipv4_mapped
            client_ip = str(address)

    await _enforce_limit(
        request,
        "daily-query-ip",
        client_ip,
        DAILY_QUERY_IP_LIMIT,
        SECONDS_PER_DAY,
        detail=f"Daily limit of {DAILY_QUERY_IP_LIMIT} queries reached.",
    )


async def _enforce_limit(
    request: Request,
    bucket: str,
    identity: str,
    limit: int,
    window: int,
    *,
    detail: str,
) -> None:
    limiter: RateLimiter = request.app.state.rate_limiter
    try:
        retry_after = await limiter.consume(bucket, identity, limit, window)
    except RedisError as exc:
        logger.exception("Shared rate limiter unavailable")
        raise HTTPException(status_code=503, detail="Rate limiter unavailable") from exc
    if retry_after is not None:
        raise HTTPException(
            status_code=429,
            detail=detail,
            headers={"Retry-After": str(retry_after)},
        )
