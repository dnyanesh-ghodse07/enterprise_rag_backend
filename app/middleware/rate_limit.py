"""Fixed-window rate limits for IP addresses and authenticated tenants."""

import logging
from ipaddress import IPv6Address, ip_address
from math import ceil
from time import time
from uuid import UUID

from fastapi import HTTPException, Request, Response
from starlette.middleware.base import BaseHTTPMiddleware

from app.api.errors import error_response
from app.config import get_settings
from app.core.rate_limit_store import PostgresRateLimitStore, RateLimitUnavailable

settings = get_settings()
logger = logging.getLogger(__name__)
DAILY_QUERY_IP_LIMIT = 15
SECONDS_PER_DAY = 24 * 60 * 60
UNAVAILABLE_MESSAGE = (
    "Rate limiting is temporarily unavailable. Please try again later."
)


class RateLimiter:
    def __init__(self, store: PostgresRateLimitStore | None = None) -> None:
        self.store = store
        self._windows: dict[str, tuple[int, dict[str, int]]] = {}

    async def consume(
        self, bucket: str, identity: str, limit: int, seconds: int
    ) -> int | None:
        if self.store is not None:
            count, retry_after = await self.store.increment(bucket, identity, seconds)
        else:
            now = time()
            window = int(now // seconds)
            retry_after = ceil((window + 1) * seconds - now)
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
        except RateLimitUnavailable:
            logger.exception("Shared rate limiter unavailable")
            return error_response(503, message=UNAVAILABLE_MESSAGE)
        if retry_after is None:
            return await call_next(request)

        return error_response(
            429,
            details={"retry_after_seconds": retry_after},
            headers={"Retry-After": str(retry_after)},
        )


async def check_tenant_limit(
    request: Request, tenant_id: UUID, *, upload: bool = False
) -> None:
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
        detail="Your organization reached its rate limit. Wait before retrying.",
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
        detail=f"Daily limit of {DAILY_QUERY_IP_LIMIT} queries reached. Wait before retrying.",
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
    except RateLimitUnavailable as exc:
        logger.exception("Shared rate limiter unavailable")
        raise HTTPException(status_code=503, detail=UNAVAILABLE_MESSAGE) from exc
    if retry_after is not None:
        raise HTTPException(
            status_code=429,
            detail=detail,
            headers={"Retry-After": str(retry_after)},
        )
