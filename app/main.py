"""FastAPI application and resource lifecycle."""

import logging
from asyncio import CancelledError, create_task
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.router import api_router
from app.config import EnvironmentType, get_settings
from app.core.database import async_session_factory, engine
from app.core.exceptions import CognixError
from app.core.logging_config import setup_logging
from app.core.observability import AITraceMiddleware, arize_tracing
from app.core.pipeline.job_queue import JobQueue
from app.core.rate_limit_store import PostgresRateLimitStore
from app.core.vector_store import QdrantService
from app.middleware.rate_limit import RateLimiter, RateLimitMiddleware
from app.middleware.upload_limit import UploadLimitMiddleware

settings = get_settings()
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging(settings.log_level, settings.log_format)
    logger.info(
        "Starting %s %s (%s)", settings.app_name, settings.app_version, settings.environment
    )

    async with arize_tracing(settings) as tracer:
        app.state.ai_tracer = tracer
        job_queue = JobQueue()
        cleanup = None
        try:
            qdrant = QdrantService()
            try:
                await qdrant.initialize()
            finally:
                await qdrant.client.close()
            await job_queue.start(async_session_factory)
            rate_limiter: RateLimiter = app.state.rate_limiter
            if rate_limiter.store is not None:
                cleanup = create_task(
                    rate_limiter.store.prune_periodically(), name="rate-limit-cleanup"
                )
            yield
        finally:
            app.state.ai_tracer = None
            if cleanup is not None:
                cleanup.cancel()
                with suppress(CancelledError):
                    await cleanup
            await job_queue.stop()
            await engine.dispose()


def create_app() -> FastAPI:
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="Secure, multi-tenant RAG with document processing and agents.",
        docs_url="/docs" if settings.debug else None,
        redoc_url="/redoc" if settings.debug else None,
        openapi_url="/openapi.json" if settings.debug else None,
        lifespan=lifespan,
    )

    store = None
    if settings.environment in (EnvironmentType.STAGING, EnvironmentType.PRODUCTION):
        store = PostgresRateLimitStore(engine)
    app.state.rate_limiter = RateLimiter(store)
    app.add_middleware(
        UploadLimitMiddleware, prefix=settings.api_prefix, file_limit=settings.max_upload_size_bytes
    )
    app.add_middleware(RateLimitMiddleware)
    if settings.arize_enabled:
        app.add_middleware(AITraceMiddleware, prefix=settings.api_prefix)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["Retry-After"],
    )

    @app.exception_handler(CognixError)
    async def cognix_error_handler(request: Request, exc: CognixError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": {
                    "code": exc.code,
                    "message": exc.message,
                    "details": jsonable_encoder(exc.details),
                }
            },
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        errors = exc.errors()
        if request.url.path.startswith(f"{settings.api_prefix}/auth/"):
            errors = [
                {key: value for key, value in error.items() if key not in ("input", "ctx")}
                for error in errors
            ]
        return JSONResponse(status_code=422, content={"detail": jsonable_encoder(errors)})

    @app.exception_handler(Exception)
    async def general_error_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.error("Unhandled request error", exc_info=exc)
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "code": "INTERNAL_ERROR",
                    "message": "An unexpected error occurred. Please try again later.",
                    "details": {"type": type(exc).__name__} if settings.debug else {},
                }
            },
        )

    @app.get("/")
    async def root() -> dict[str, str]:
        return {"message": "Welcome to the Cognix API", "docs": "/docs"}

    app.include_router(api_router, prefix=settings.api_prefix)
    return app


app = create_app()
