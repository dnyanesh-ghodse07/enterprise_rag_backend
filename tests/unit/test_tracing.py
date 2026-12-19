"""Tracing helpers record OpenInference spans and never change results."""

import json
from uuid import uuid4

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from app.config import get_settings
from app.core import tracing
from app.core.agent.registry import ToolRegistry
from app.core.agent.tools import Tool
from app.core.tracing import SpanKind
from app.core.vector_store.schemas import SearchResult


@pytest.fixture
def spans(monkeypatch):
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(tracing, "_tracer", provider.get_tracer("test"))
    return exporter


class Service:
    @tracing.traced("svc.ask", SpanKind.CHAIN)
    async def ask(self, question, user_id, tenant_id, conversation_id=None):
        tracing.set_output(f"answer to {question}")
        return "ok"

    @tracing.traced("svc.stream", SpanKind.CHAIN)
    async def stream(self, question):
        self.closed = False
        try:
            for token in ("a", "b", "c"):
                yield token
            tracing.set_output("abc")
        finally:
            self.closed = True

    @tracing.traced("svc.fail", SpanKind.AGENT)
    async def fail(self, question):
        raise ValueError("boom")


async def test_traced_coroutine_records_call_attributes(spans):
    user_id, tenant_id, conversation_id = uuid4(), uuid4(), uuid4()

    result = await Service().ask(
        "hi", user_id, tenant_id=tenant_id, conversation_id=conversation_id
    )

    assert result == "ok"
    [span] = spans.get_finished_spans()
    assert span.name == "svc.ask"
    assert span.status.status_code is StatusCode.OK
    assert span.attributes["openinference.span.kind"] == "CHAIN"
    assert span.attributes["input.value"] == "hi"
    assert span.attributes["output.value"] == "answer to hi"
    assert span.attributes["user.id"] == str(user_id)
    assert span.attributes["session.id"] == str(conversation_id)
    assert json.loads(span.attributes["metadata"]) == {"tenant_id": str(tenant_id)}


async def test_traced_stream_spans_the_whole_iteration(spans):
    service = Service()

    tokens = [token async for token in service.stream("q")]

    assert tokens == ["a", "b", "c"]
    [span] = spans.get_finished_spans()
    assert span.status.status_code is StatusCode.OK
    assert span.attributes["output.value"] == "abc"


async def test_closing_a_traced_stream_early_closes_the_inner_generator(spans):
    service = Service()
    stream = service.stream("q")

    assert await anext(stream) == "a"
    await stream.aclose()

    assert service.closed
    [span] = spans.get_finished_spans()
    assert span.status.status_code is not StatusCode.ERROR


async def test_exception_marks_span_error_and_propagates(spans):
    with pytest.raises(ValueError, match="boom"):
        await Service().fail("q")

    [span] = spans.get_finished_spans()
    assert span.status.status_code is StatusCode.ERROR
    assert span.events[0].name == "exception"


async def test_tool_errors_are_returned_and_marked_on_the_span(spans):
    async def broken(**kwargs):
        raise RuntimeError("down")

    registry = ToolRegistry()
    registry.register(Tool(name="lookup", description="d", handler=broken))

    result = await registry.execute("lookup", {"q": "x"})

    assert result == "Error executing lookup: down"
    [span] = spans.get_finished_spans()
    assert span.name == "lookup"
    assert span.attributes["openinference.span.kind"] == "TOOL"
    assert span.attributes["tool.parameters"] == '{"q": "x"}'
    assert span.status.status_code is StatusCode.ERROR


async def test_record_documents_uses_retrieval_attributes(spans):
    result = SearchResult(
        chunk_id="c1", document_id="d1", tenant_id="t1", content="text", score=0.8
    )

    with tracing.span("retrieve", SpanKind.RETRIEVER):
        tracing.record_documents([result])

    [span] = spans.get_finished_spans()
    assert span.attributes["retrieval.documents.0.document.id"] == "c1"
    assert span.attributes["retrieval.documents.0.document.content"] == "text"
    assert span.attributes["retrieval.documents.0.document.score"] == 0.8
    assert (
        json.loads(span.attributes["retrieval.documents.0.document.metadata"])["document_id"]
        == "d1"
    )


def test_setup_is_off_in_testing_and_without_credentials():
    settings = get_settings()
    assert tracing.setup_tracing(settings) is False

    local = settings.model_copy(
        update={"environment": "local", "arize_space_id": "", "arize_api_key": ""}
    )
    assert tracing.setup_tracing(local) is False
