import json
import logging
from contextlib import asynccontextmanager

import httpx
import pytest
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from openai import AsyncOpenAI
from openai.types import CreateEmbeddingResponse
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from app.config import Settings
from app.core import observability
from app.core.llm import openai_client
from app.core.llm.base import LLMMessage


@pytest.fixture
def exporter(monkeypatch):
    exporter = InMemorySpanExporter()

    def make_exporter(*, endpoint, headers, timeout):
        assert endpoint == "https://otlp.eu-west-1a.arize.com/v1/traces"
        assert headers == {"arize-space-id": "test-space", "arize-api-key": "test-key"}
        return exporter

    monkeypatch.setattr(observability, "OTLPSpanExporter", make_exporter)
    return exporter


def tracing_settings(sample_rate=1):
    return Settings(
        arize_enabled=True,
        arize_space_id="test-space",
        arize_api_key="test-key",
        arize_region="eu",
        arize_project_name="cognix-test",
        arize_sample_rate=sample_rate,
    )


@pytest.mark.parametrize(("sample_rate", "log_usage"), [(0, False), (0, True), (1, True)])
async def test_streaming_chat_exports_only_metadata(
    monkeypatch, exporter, caplog, sample_rate, log_usage
):
    settings = tracing_settings(sample_rate).model_copy(update={"ai_usage_log_enabled": log_usage})
    monkeypatch.setattr(observability, "get_settings", lambda: settings)
    caplog.set_level(logging.INFO, logger="app.ai_usage")

    chunk = {"id": "test", "object": "chat.completion.chunk", "created": 0, "model": "test-model"}
    first = {**chunk, "choices": [{"index": 0, "delta": {"content": "private answer"}}]}
    last = {
        **chunk,
        "choices": [],
        "usage": {
            "prompt_tokens": 5,
            "completion_tokens": 2,
            "total_tokens": 7,
            "prompt_tokens_details": {"cached_tokens": 3},
            "completion_tokens_details": {"reasoning_tokens": 1},
        },
    }

    def reply(request):
        body = json.loads(request.content)
        assert body["messages"][0]["content"] == "private question"
        include_usage = sample_rate or log_usage
        assert body.get("stream_options") == ({"include_usage": True} if include_usage else None)
        payload = f"data: {json.dumps(first)}\n\ndata: {json.dumps(last)}\n\ndata: [DONE]\n\n"
        return httpx.Response(200, text=payload, headers={"content-type": "text/event-stream"})

    @asynccontextmanager
    async def lifespan(app):
        async with observability.arize_tracing(settings) as tracer:
            app.state.ai_tracer = tracer
            yield

    app = FastAPI(lifespan=lifespan)
    app.add_middleware(observability.AITraceMiddleware, prefix="/api/v1")

    @app.post("/api/v1/chat/ask")
    async def ask():
        messages = [LLMMessage(role="user", content="private question")]
        return StreamingResponse(openai_client.OpenAIClient().stream(messages))

    async with AsyncOpenAI(
        api_key="test-openai-key",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(reply)),
    ) as sdk:
        monkeypatch.setattr(openai_client, "AsyncOpenAI", lambda **kwargs: sdk)
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app, root_path="/proxy"), base_url="http://test"
            ) as client,
        ):
            response = await client.post("/proxy/api/v1/chat/ask")

    assert response.text == "private answer"
    records = [record for record in caplog.records if record.name == "app.ai_usage"]
    if log_usage:
        (record,) = records
        assert record.event == "ai.usage"
        assert record.operation == "openai.chat.completions.stream"
        assert record.usage_reported is True
        assert record.input_tokens == 5
        assert record.output_tokens == 2
        assert record.total_tokens == 7
        assert record.cached_input_tokens == 3
        assert record.reasoning_tokens == 1
        assert "private" not in repr(vars(record))
    else:
        assert not records

    spans = {span.name: span for span in exporter.get_finished_spans()}
    if not sample_rate:
        assert not spans
        return

    root = spans["cognix.chat.ask"]
    completion = spans["openai.chat.completions.stream"]
    assert completion.parent == root.context
    assert root.resource.attributes["openinference.project.name"] == "cognix-test"
    assert root.attributes["http.response.status_code"] == 200
    assert dict(completion.attributes) == {
        "openinference.span.kind": "LLM",
        "llm.model_name": "test-model",
        "llm.provider": "openai",
        "cognix.ai.usage_reported": True,
        "llm.token_count.prompt": 5,
        "llm.token_count.completion": 2,
        "llm.token_count.total": 7,
        "llm.token_count.prompt_details.cache_read": 3,
        "llm.token_count.completion_details.reasoning": 1,
    }
    assert not completion.events


async def test_failed_provider_call_exports_exception_type_without_message(
    exporter, caplog, monkeypatch
):
    settings = tracing_settings()
    monkeypatch.setattr(observability, "get_settings", lambda: settings)
    caplog.set_level(logging.INFO, logger="app.ai_usage")

    async def fail():
        raise ValueError("private document excerpt")

    async with observability.arize_tracing(settings):
        with pytest.raises(ValueError, match="private document excerpt"):
            await observability.trace_openai_call("openai.embeddings", "EMBEDDING", "test", fail())

    (span,) = exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.ERROR
    assert span.status.description is None
    assert span.attributes["error.type"] == "ValueError"
    assert span.attributes["cognix.ai.usage_reported"] is False
    assert not span.events

    (record,) = [record for record in caplog.records if record.name == "app.ai_usage"]
    assert record.outcome == "failed"
    assert record.usage_reported is False
    assert record.total_tokens is None
    assert "private" not in repr(vars(record))


async def test_embedding_usage_is_logged_without_tracing(caplog, monkeypatch):
    settings = Settings(arize_enabled=False, ai_usage_log_enabled=True)
    monkeypatch.setattr(observability, "get_settings", lambda: settings)
    caplog.set_level(logging.INFO, logger="app.ai_usage")

    async def embed():
        return CreateEmbeddingResponse.model_validate(
            {
                "object": "list",
                "data": [],
                "model": "embedding-model",
                "usage": {"prompt_tokens": 12, "total_tokens": 12},
            }
        )

    response = await observability.trace_openai_call(
        "openai.embeddings", "EMBEDDING", "test", embed()
    )

    (record,) = [record for record in caplog.records if record.name == "app.ai_usage"]
    assert record.outcome == "completed"
    assert record.model == response.model
    assert record.input_tokens == record.total_tokens == 12
    assert record.output_tokens is None
