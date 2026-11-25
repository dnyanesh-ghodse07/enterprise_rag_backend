import logging
from asyncio import timeout
from datetime import UTC, datetime

import httpx
from asyncpg import PostgresError
from fastapi import APIRouter, Request
from fastapi.responses import Response
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError

from app.api.errors import error_response
from app.config import get_settings
from app.core.database import engine
from app.core.exceptions import ExternalServiceError
from app.core.storage import get_storage
from app.middleware.rate_limit import RateLimiter
from app.models.rate_limit import rate_limit_counters
from app.schemas.common import ErrorResponse, HealthResponse

router = APIRouter()

settings = get_settings()
logger = logging.getLogger(__name__)

@router.get(
    "",
    response_model=HealthResponse,
    summary="Basic health check",
    description="Returns the basic health status of the application.",
    responses={
        200:{
            "description": "Application is healthy",
            "content":{
                "application/json":{
                    "example":{
                        "status":"healthy",
                        "name":"Cognix",
                        "version":"0.1.0",
                        "environment":"development",
                        "timestamp":"2023-01-01T00:00:00.000Z",
                        "checks": {}
                    }
                }
            }
        }
    }
)
async def health_check() -> HealthResponse:
    """
    Basic liveness probe.
    
    Returns 200 if the process is running.
    Does NOT check external dependencies.
    
    Used by: Kubernetes liveness probe, uptime monitors.
    """
    return HealthResponse(
        status="healthy",
        name=settings.app_name,
        version=settings.app_version,
        environment=settings.environment,
        timestamp=datetime.now(UTC),
        checks={}
    )


@router.get(
    "/ready",
    response_model=HealthResponse,
    summary="Readiness check",
    description="Checks if the application and all its dependencies are ready to serve traffic.",
    responses={
        200: {
            "description": "Application is ready to serve traffic",
        },
        503: {
            "description": "A dependency is unavailable",
            "model": ErrorResponse,
        }
    }
)
async def readiness_check(request: Request) -> HealthResponse | Response:
    """
    Readiness probe — checks all dependencies.
    
    Checks:
    - Database connectivity and the shared rate-limit table when enabled
    - Qdrant connectivity
    - Storage availability
    
    If any check fails, returns 503 (Service Unavailable).
    
    Used by: Kubernetes readiness probe, load balancers.
    """
    checks: dict[str, str] = {}
    
    # ─── Database Check ────────────────────────────────────────
    limiter: RateLimiter = request.app.state.rate_limiter
    database_check = select(1)
    if limiter.store is not None:
        database_check = database_check.select_from(rate_limit_counters).limit(0)
    try:
        async with timeout(2), engine.connect() as conn:
            await conn.execute(database_check)
        checks["database"] = "connected"
    except (PostgresError, SQLAlchemyError, OSError) as e:
        logger.warning("database readiness check failed (%s)", type(e).__name__)
        checks["database"] = "unavailable"
    
    # ─── Qdrant Check ──────────────────────────────────────────
    try:
        health_url = f"{settings.qdrant_endpoint}/healthz"
        headers = {}
        if settings.qdrant_api_key:
            headers["api-key"] = settings.qdrant_api_key

        async with httpx.AsyncClient(timeout=2.0) as client:
            response = await client.get(health_url, headers=headers)
            response.raise_for_status()
        checks["qdrant"] = "connected"
    except (httpx.HTTPError, httpx.InvalidURL) as e:
        logger.warning("qdrant readiness check failed (%s)", type(e).__name__)
        checks["qdrant"] = "unavailable"
    
    try:
        async with timeout(5):
            await get_storage().check_ready()
        checks["storage"] = "connected"
    except (ExternalServiceError, OSError) as e:
        logger.warning("storage readiness check failed (%s)", type(e).__name__)
        checks["storage"] = "unavailable"

    all_healthy = all(value == "connected" for value in checks.values())
    response = HealthResponse(
        status="healthy" if all_healthy else "degraded",
        version=settings.app_version,
        environment=settings.environment,
        timestamp=datetime.now(UTC),
        checks=checks,
    )
    if not all_healthy:
        return error_response(
            503,
            code="SERVICE_NOT_READY",
            message="A required service is unavailable. Please try again later.",
            details=response.model_dump(mode="json"),
        )
    return response
    
@router.get("/live", summary="Liveness check")
async def liveness() -> dict:
    """Process is alive."""
    return {"status": "alive"}
