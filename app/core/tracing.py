"""
Arize AX tracing through OpenTelemetry and OpenInference.

Tracing is opt-in: it starts only when ARIZE_SPACE_ID and ARIZE_API_KEY are
set, and never in the testing environment. When it is off, the spans created
here are non-recording no-ops, so instrumented code needs no checks.

OpenAI calls are traced by the OpenInference instrumentor. RAG, agent and
tool spans are added with `traced` and `span` so each request forms one trace.
"""

import functools
import inspect
import json
import logging
from collections.abc import Callable, Iterator, Sequence
from contextlib import aclosing, contextmanager
from typing import TYPE_CHECKING, Any

from openinference.semconv.trace import DocumentAttributes, RerankerAttributes, SpanAttributes
from openinference.semconv.trace import OpenInferenceSpanKindValues as SpanKind
from opentelemetry import trace
from opentelemetry.trace import Span, Status, StatusCode

from app.config import EnvironmentType, Settings

if TYPE_CHECKING:
    from opentelemetry.sdk.trace import TracerProvider

    from app.core.vector_store.schemas import SearchResult

__all__ = [
    "SpanKind",
    "record_documents",
    "record_reranker",
    "set_error",
    "set_input",
    "set_output",
    "set_session",
    "setup_tracing",
    "shutdown_tracing",
    "span",
    "traced",
]

logger = logging.getLogger(__name__)

# A proxy tracer: it records once setup_tracing installs the global provider.
_tracer = trace.get_tracer("rioai")
_provider: "TracerProvider | None" = None


def setup_tracing(settings: Settings) -> bool:
    """Register the Arize exporter and instrument OpenAI. Returns whether tracing is on."""
    global _provider
    if _provider is not None:
        return True
    if settings.environment == EnvironmentType.TESTING:
        return False
    if not (settings.arize_space_id.strip() and settings.arize_api_key.strip()):
        logger.info("Arize tracing disabled: ARIZE_SPACE_ID and ARIZE_API_KEY are not set")
        return False

    from arize.otel import register
    from openinference.instrumentation.openai import OpenAIInstrumentor

    _provider = register(
        space_id=settings.arize_space_id,
        api_key=settings.arize_api_key,
        project_name=settings.arize_project_name,
        verbose=False,
    )
    OpenAIInstrumentor().instrument(tracer_provider=_provider)
    logger.info("Arize tracing enabled for project %s", settings.arize_project_name)
    return True


def shutdown_tracing() -> None:
    """Flush pending spans. Blocks, so call it off the event loop."""
    if _provider is not None:
        _provider.shutdown()


@contextmanager
def span(
    name: str,
    kind: SpanKind,
    attributes: dict[str, Any] | None = None,
) -> Iterator[Span]:
    """
    Start a span as the current span.

    An exception marks it ERROR and is re-raised. Otherwise it ends OK unless
    the body already set a status, for example with `set_error`.
    """
    attrs = {SpanAttributes.OPENINFERENCE_SPAN_KIND: kind.value, **(attributes or {})}
    with _tracer.start_as_current_span(name, attributes=attrs) as current:
        yield current
        if current.is_recording() and current.status.status_code is StatusCode.UNSET:
            current.set_status(Status(StatusCode.OK))


def _call_attributes(signature: inspect.Signature, args: tuple, kwargs: dict) -> dict[str, Any]:
    """Span attributes from the question, user, tenant and conversation arguments."""
    arguments = signature.bind_partial(*args, **kwargs).arguments
    attrs: dict[str, Any] = {}
    if (question := arguments.get("question")) is not None:
        attrs[SpanAttributes.INPUT_VALUE] = str(question)
    if (user_id := arguments.get("user_id")) is not None:
        attrs[SpanAttributes.USER_ID] = str(user_id)
    if (conversation_id := arguments.get("conversation_id")) is not None:
        attrs[SpanAttributes.SESSION_ID] = str(conversation_id)
    if (tenant_id := arguments.get("tenant_id")) is not None:
        attrs[SpanAttributes.METADATA] = json.dumps({"tenant_id": str(tenant_id)})
    return attrs


def traced(name: str, kind: SpanKind) -> Callable:
    """
    Wrap an async function or async generator in a span.

    Arguments named question, user_id, tenant_id and conversation_id are
    recorded. The body records its output with `set_output`.
    """

    def decorate(func: Callable) -> Callable:
        signature = inspect.signature(func)

        if inspect.isasyncgenfunction(func):

            @functools.wraps(func)
            async def stream_wrapper(*args, **kwargs):
                with span(name, kind, _call_attributes(signature, args, kwargs)):
                    async with aclosing(func(*args, **kwargs)) as events:
                        async for event in events:
                            yield event

            return stream_wrapper

        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            with span(name, kind, _call_attributes(signature, args, kwargs)):
                return await func(*args, **kwargs)

        return wrapper

    return decorate


def set_input(value: str) -> None:
    trace.get_current_span().set_attribute(SpanAttributes.INPUT_VALUE, value)


def set_output(value: str) -> None:
    trace.get_current_span().set_attribute(SpanAttributes.OUTPUT_VALUE, value)


def set_session(conversation_id: object) -> None:
    """Group the trace with its conversation, which may be created during the request."""
    trace.get_current_span().set_attribute(SpanAttributes.SESSION_ID, str(conversation_id))


def set_error(exc: BaseException) -> None:
    """Mark the current span failed for an exception the code handles itself."""
    current = trace.get_current_span()
    current.record_exception(exc)
    current.set_status(Status(StatusCode.ERROR, f"{type(exc).__name__}: {exc}"))


def _document_attributes(prefix: str, results: Sequence["SearchResult"]) -> dict[str, Any]:
    """OpenInference attributes for a list of chunks, under `prefix.<index>`."""
    attributes: dict[str, Any] = {}
    for i, result in enumerate(results):
        item = f"{prefix}.{i}"
        attributes |= {
            f"{item}.{DocumentAttributes.DOCUMENT_ID}": result.chunk_id,
            f"{item}.{DocumentAttributes.DOCUMENT_CONTENT}": result.content,
            f"{item}.{DocumentAttributes.DOCUMENT_SCORE}": result.score,
            f"{item}.{DocumentAttributes.DOCUMENT_METADATA}": json.dumps(
                {
                    "document_id": result.document_id,
                    "document_title": result.document_title,
                    "page_number": result.page_number,
                    "version": result.version,
                }
            ),
        }
    return attributes


def record_documents(results: Sequence["SearchResult"]) -> None:
    """Record retrieved chunks on the current RETRIEVER span."""
    current = trace.get_current_span()
    if not current.is_recording():
        return
    current.set_attributes(_document_attributes(SpanAttributes.RETRIEVAL_DOCUMENTS, results))


def record_reranker(
    query: str,
    model_name: str,
    top_k: int,
    input_results: Sequence["SearchResult"],
    output_results: Sequence["SearchResult"],
) -> None:
    """Record a rerank's input and output chunks on the current RERANKER span."""
    current = trace.get_current_span()
    if not current.is_recording():
        return
    current.set_attributes(
        {
            RerankerAttributes.RERANKER_QUERY: query,
            RerankerAttributes.RERANKER_MODEL_NAME: model_name,
            RerankerAttributes.RERANKER_TOP_K: top_k,
            **_document_attributes(RerankerAttributes.RERANKER_INPUT_DOCUMENTS, input_results),
            **_document_attributes(RerankerAttributes.RERANKER_OUTPUT_DOCUMENTS, output_results),
        }
    )
