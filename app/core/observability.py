"""Record OpenAI usage and export metadata-only OpenInference spans to Arize AX."""

import logging
from asyncio import CancelledError, to_thread
from collections.abc import AsyncIterator, Awaitable, Iterator
from contextlib import asynccontextmanager, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Literal

from openai.types import CompletionUsage, CreateEmbeddingResponse
from openai.types.chat import ChatCompletion
from openai.types.create_embedding_response import Usage as EmbeddingUsage
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.sdk.trace.sampling import ParentBased, TraceIdRatioBased
from opentelemetry.trace import INVALID_SPAN, Span, StatusCode, Tracer, use_span
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)
usage_logger = logging.getLogger("app.ai_usage")
_AX_HOSTS = {
    "us": "otlp.arize.com",
    "eu": "otlp.eu-west-1a.arize.com",
    "ca": "otlp.ca-central-1a.arize.com",
}
_tracer: ContextVar[Tracer | None] = ContextVar("cognix_ai_tracer", default=None)


@asynccontextmanager
async def arize_tracing(settings: Settings) -> AsyncIterator[Tracer | None]:
    if not settings.arize_enabled or settings.arize_sample_rate == 0:
        yield None
        return

    space_id = settings.arize_space_id.strip()
    api_key = settings.arize_api_key.get_secret_value().strip()
    if not (space_id and api_key):
        logger.warning("Arize tracing requires ARIZE_SPACE_ID and ARIZE_API_KEY")
        yield None
        return

    project = settings.arize_project_name.strip() or f"cognix-{settings.environment.value}"
    exporter = OTLPSpanExporter(
        endpoint=f"https://{_AX_HOSTS[settings.arize_region]}/v1/traces",
        headers={"arize-space-id": space_id, "arize-api-key": api_key},
        timeout=5,
    )
    provider = TracerProvider(
        resource=Resource({"service.name": "cognix", "openinference.project.name": project}),
        sampler=ParentBased(TraceIdRatioBased(settings.arize_sample_rate)),
        shutdown_on_exit=False,
    )
    provider.add_span_processor(BatchSpanProcessor(exporter))
    tracer = provider.get_tracer(__name__)
    try:
        # Job workers inherit this context when the lifespan creates their tasks.
        with _tracer.set(tracer):
            yield tracer
    finally:
        await to_thread(provider.shutdown)


@contextmanager
def ai_span(name: str, kind: str, *, activate: bool = True) -> Iterator[Span]:
    tracer = _tracer.get()
    if tracer is None:
        yield INVALID_SPAN
        return

    span = tracer.start_span(name, attributes={"openinference.span.kind": kind})
    # A streaming leaf span can outlive an individual yield without becoming current.
    context = use_span(span, record_exception=False, set_status_on_exception=False)
    try:
        with context if activate else nullcontext():
            yield span
    except (Exception, CancelledError) as exc:
        span.set_attribute("error.type", type(exc).__name__)
        span.set_status(StatusCode.ERROR)
        raise
    finally:
        span.end()


@dataclass
class OpenAICall:
    model: str
    capture_usage: bool
    usage: CompletionUsage | EmbeddingUsage | None = None


@contextmanager
def openai_call(
    name: str, kind: Literal["LLM", "EMBEDDING"], model: str, *, streaming: bool = False
) -> Iterator[OpenAICall]:
    """Measure one SDK call or stream and report usage even when its span is unsampled."""
    log_usage = get_settings().ai_usage_log_enabled and usage_logger.isEnabledFor(logging.INFO)
    with ai_span(name, kind, activate=not streaming) as span:
        call = OpenAICall(model, capture_usage=log_usage or span.is_recording())
        outcome = "completed"
        try:
            yield call
        except CancelledError, GeneratorExit:
            outcome = "interrupted"
            raise
        except Exception:
            outcome = "failed"
            raise
        else:
            span.set_status(StatusCode.OK)
        finally:
            if call.capture_usage:
                _record_openai_usage(span, name, kind, call, outcome, log_usage=log_usage)


def _record_openai_usage(
    span: Span, name: str, kind: str, call: OpenAICall, outcome: str, *, log_usage: bool
) -> None:
    usage = call.usage
    input_tokens = usage.prompt_tokens if usage is not None else None
    total_tokens = usage.total_tokens if usage is not None else None
    output_tokens = cached_tokens = reasoning_tokens = None
    if isinstance(usage, CompletionUsage):
        output_tokens = usage.completion_tokens
        if usage.prompt_tokens_details is not None:
            cached_tokens = usage.prompt_tokens_details.cached_tokens
        if usage.completion_tokens_details is not None:
            reasoning_tokens = usage.completion_tokens_details.reasoning_tokens

    if span.is_recording():
        model_attribute = "llm.model_name" if kind == "LLM" else "embedding.model_name"
        span.set_attribute(model_attribute, call.model)
        if kind == "LLM":
            span.set_attribute("llm.provider", "openai")
        span.set_attribute("cognix.ai.usage_reported", usage is not None)
        for attribute, count in (
            ("llm.token_count.prompt", input_tokens),
            ("llm.token_count.completion", output_tokens),
            ("llm.token_count.total", total_tokens),
            ("llm.token_count.prompt_details.cache_read", cached_tokens),
            ("llm.token_count.completion_details.reasoning", reasoning_tokens),
        ):
            if count is not None:
                span.set_attribute(attribute, count)

    if log_usage:
        usage_logger.info(
            "AI usage %s %s (%s), %s total tokens",
            name,
            call.model,
            outcome,
            total_tokens if total_tokens is not None else "unknown",
            extra={
                "event": "ai.usage",
                "provider": "openai",
                "operation": name,
                "model": call.model,
                "outcome": outcome,
                "usage_reported": usage is not None,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": total_tokens,
                "cached_input_tokens": cached_tokens,
                "reasoning_tokens": reasoning_tokens,
            },
        )


async def trace_openai_call[Response: ChatCompletion | CreateEmbeddingResponse](
    name: str, kind: Literal["LLM", "EMBEDDING"], model: str, request: Awaitable[Response]
) -> Response:
    with openai_call(name, kind, model) as call:
        response = await request
        if call.capture_usage:
            call.model = response.model
            call.usage = response.usage
        return response


class AITraceMiddleware:
    """Group AI spans under selected endpoints for the full ASGI response lifetime."""

    def __init__(self, app: ASGIApp, prefix: str) -> None:
        self.app = app
        self.routes = {
            f"{prefix}/chat/ask": ("cognix.chat.ask", "CHAIN"),
            f"{prefix}/chat/analyze-query": ("cognix.chat.analyze", "CHAIN"),
            f"{prefix}/agent/ask": ("cognix.agent.ask", "AGENT"),
            f"{prefix}/search": ("cognix.search", "CHAIN"),
        }

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] != "POST":
            await self.app(scope, receive, send)
            return

        tracer = getattr(scope["app"].state, "ai_tracer", None)
        path = scope["path"]
        root_path = scope.get("root_path", "").rstrip("/")
        if root_path and path.startswith(f"{root_path}/"):
            path = path[len(root_path) :]
        route = self.routes.get(path)
        with _tracer.set(tracer):
            if route is None or tracer is None:
                await self.app(scope, receive, send)
                return
            with ai_span(*route) as span:
                await self._trace_response(span, scope, receive, send)

    async def _trace_response(self, span: Span, scope: Scope, receive: Receive, send: Send) -> None:
        status_code = None

        async def traced_send(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
                span.set_attribute("http.response.status_code", status_code)
            await send(message)

        await self.app(scope, receive, traced_send)
        if status_code is not None:
            if status_code >= 500:
                span.set_status(StatusCode.ERROR)
            elif status_code < 400:
                span.set_status(StatusCode.OK)
