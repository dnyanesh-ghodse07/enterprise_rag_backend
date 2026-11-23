import logging
from asyncio import timeout
from datetime import UTC, datetime

import httpx
from asyncpg import PostgresError
from fastapi import APIRouter
from fastapi.responses import JSONResponse
from redis.asyncio import Redis
from redis.exceptions import RedisError
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from app.config import get_settings
from app.core.database import engine
from app.schemas.common import HealthResponse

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
            "description": "Application is NOT ready (dependency check failed)",
        }
    }
)
async def readiness_check() -> HealthResponse:
    """
    Readiness probe — checks all dependencies.
    
    Checks:
    - Database connectivity
    - Redis connectivity  
    - Qdrant connectivity
    
    If any check fails, returns 503 (Service Unavailable).
    
    Used by: Kubernetes readiness probe, load balancers.
    """
    checks: dict[str, str] = {}
    all_healthy = True
    
    # ─── Database Check ────────────────────────────────────────
    try:
        async with timeout(2), engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        checks["database"] = "connected"
    except (PostgresError, SQLAlchemyError, OSError) as e:
        logger.warning("database readiness check failed (%s)", type(e).__name__)
        checks["database"] = "unavailable"
        all_healthy = False
    
    # ─── Redis Check ───────────────────────────────────────────
    try:
        async with Redis.from_url(
            settings.redis_url,
            socket_connect_timeout=1,
            socket_timeout=1,
        ) as redis:
            await redis.ping()
        checks["redis"] = "connected"
    except (RedisError, ValueError, OSError) as e:
        logger.warning("redis readiness check failed (%s)", type(e).__name__)
        checks["redis"] = "unavailable"
        all_healthy = False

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
        all_healthy = False
    
    status_code = 200 if all_healthy else 503
    
    response = HealthResponse(
        status="healthy" if all_healthy else "degraded",
        version=settings.app_version,
        environment=settings.environment,
        timestamp=datetime.now(UTC),
        checks=checks,
    )
    
    return JSONResponse(
        status_code=status_code,
        content=response.model_dump(mode='json'),
    )
    
@router.get("/live", summary="Liveness check")
async def liveness() -> dict:
    """Process is alive."""
    return {"status": "alive"}