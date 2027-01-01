"""Chat finds exact IDs that vector search misses."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from sqlalchemy import select

from app.core.exceptions import ExternalServiceError
from app.core.llm import LLMResponse, PromptBuilder, prompt_builder
from app.core.vector_store import SearchResult, SearchResults
from app.models import Document
from app.models.conversation import Message
from app.models.document_chunk import DocumentChunk
from app.services.search_service import SearchService

pytestmark = pytest.mark.integration

# Short enough for the planner to use HyDE and keep only three chunks
QUESTION = "What is ERR-4021?"


@pytest.fixture(autouse=True)
def vector_search(monkeypatch, test_user):
    """Replace OpenAI and Qdrant. Vector search never returns the exact ID."""
    tenant_id = str(test_user["tenant"].id)
    hits = [
        SearchResult(str(uuid4()), str(uuid4()), tenant_id, f"Unrelated {i}", 0.9 - i / 100)
        for i in range(10)
    ]

    async def _vector_search(*_args, limit, **_options):
        return SearchResults(hits[:limit], "", limit)

    vector_search = AsyncMock(side_effect=_vector_search)
    embedder = MagicMock(
        embed_query=AsyncMock(return_value=[0.1]),
        embed_text=AsyncMock(return_value=[0.1]),
        client=AsyncMock(),
    )

    async def _stream(**_options):
        yield "Answer"

    answer = LLMResponse(
        content="Answer", model="test", input_tokens=1000, output_tokens=100, total_tokens=1100
    )
    llm = MagicMock(generate=AsyncMock(return_value=answer), stream=_stream, last_stream=answer)
    monkeypatch.setattr("app.core.llm.openai_client.AsyncOpenAI", MagicMock())
    monkeypatch.setattr("app.core.query_intelligence.hyde.EmbeddingService", lambda: embedder)
    monkeypatch.setattr("app.core.query_intelligence.hyde.OpenAIClient", lambda **_: llm)
    monkeypatch.setattr("app.services.search_service.EmbeddingService", lambda: embedder)
    monkeypatch.setattr("app.services.rag_service.OpenAIClient", lambda: llm)
    monkeypatch.setattr(SearchService, "vector_search", vector_search)
    return vector_search


@pytest.fixture
def add_document(db_session, test_user):
    """Create a document with one chunk and return the document."""

    async def _add_document(title, content):
        tenant_id = test_user["tenant"].id
        document = Document(
            title=title,
            filename=f"{title}.txt",
            mime_type="text/plain",
            file_size=1,
            storage_key=f"{uuid4()}.txt",
            checksum="0" * 64,
            tenant_id=tenant_id,
        )
        db_session.add(document)
        await db_session.flush()
        db_session.add(
            DocumentChunk(
                document_id=document.id,
                tenant_id=tenant_id,
                version=1,
                chunk_index=0,
                content=content,
                token_count=1,
                checksum="0" * 64,
            )
        )
        await db_session.flush()
        return document

    return _add_document


async def _source_titles(client, headers, stream=False, document_ids=None):
    """Ask the question and return the titles of the chunks given to the model."""
    response = await client.post(
        "/api/v1/chat/ask",
        json={
            "question": QUESTION,
            "stream": stream,
            "document_ids": document_ids and [str(i) for i in document_ids],
        },
        headers=headers,
    )
    assert response.status_code == 200
    if not stream:
        sources = response.json()["sources"]
    else:
        events = [
            json.loads(line.removeprefix("data: ")) for line in response.text.splitlines() if line
        ]
        sources = next(event["sources"] for event in events if event["type"] == "sources")
    assert len(sources) <= 3
    return [source["document_title"] for source in sources]


@pytest.mark.parametrize("stream", [False, True])
async def test_chat_finds_an_exact_id(client, auth_headers, add_document, vector_search, stream):
    await add_document("Error Codes", "ERR-4021 means the payment timed out.")

    assert "Error Codes" in await _source_titles(client, auth_headers, stream)
    assert vector_search.await_count == 2  # HyDE and the question itself


@pytest.mark.parametrize("stream", [False, True])
async def test_document_filter_reaches_both_searches(
    client, auth_headers, add_document, vector_search, stream
):
    wanted = await add_document("Error Codes", "ERR-4021 means the payment timed out.")
    await add_document("Old Codes", "ERR-4021 was not used.")

    titles = await _source_titles(client, auth_headers, stream, [wanted.id])

    assert "Error Codes" in titles
    assert "Old Codes" not in titles
    for call in vector_search.await_args_list:
        assert call.kwargs["document_ids"] == [wanted.id]


async def _metadata(client, headers, stream, question=QUESTION):
    """Return the response metadata, from either response mode."""
    response = await client.post(
        "/api/v1/chat/ask", json={"question": question, "stream": stream}, headers=headers
    )
    assert response.status_code == 200
    if not stream:
        return response.json()["metadata"]
    last_line = [line for line in response.text.splitlines() if line][-1]
    event = json.loads(last_line.removeprefix("data: "))
    assert event["type"] == "done"
    return event["metadata"]


@pytest.mark.parametrize("stream", [False, True])
async def test_metadata_summarizes_the_request(client, auth_headers, add_document, stream):
    await add_document("Error Codes", "ERR-4021 means the payment timed out.")

    metadata = await _metadata(client, auth_headers, stream)

    assert metadata.pop("total_time_ms") > 0
    assert metadata == {
        "tokens": {"input": 1000, "output": 100, "total": 1100, "cost_estimate_usd": 0.0035},
        "model": "test",
        "query_type": "factual",
        "rewritten_query": None,
        "search_type": "hybrid",
        "chunks_retrieved": 3,
        "multi_query_used": False,
        "hyde_used": True,
        "compression_used": False,
        "rerank_used": False,
    }


@pytest.mark.parametrize("stream", [False, True])
async def test_only_sources_in_the_prompt_are_reported(
    client, auth_headers, db_session, add_document, monkeypatch, stream
):
    await add_document("Error Codes", "ERR-4021 means the payment timed out.")
    # Every context entry costs 10 tokens, so only one of three fits
    monkeypatch.setattr(prompt_builder.settings, "max_context_tokens", 15)
    monkeypatch.setattr(PromptBuilder, "count_tokens", lambda _self, _text: 10)

    titles = await _source_titles(client, auth_headers, stream)
    metadata = await _metadata(client, auth_headers, stream)

    assert len(titles) == 1
    assert metadata["chunks_retrieved"] == 1
    saved = await db_session.scalars(
        select(Message.sources_used).where(Message.role == "assistant")
    )
    assert saved.all() == [1, 1]
    stored = await db_session.scalars(select(Message.sources).where(Message.role == "assistant"))
    for sources in stored.all():
        assert [source["document_title"] for source in sources] == titles
        assert sources[0]["content"]


@pytest.mark.parametrize("stream", [False, True])
async def test_metadata_reports_the_keyword_fallback(
    client, auth_headers, add_document, monkeypatch, stream
):
    await add_document("Error Codes", "ERR-4021 means the payment timed out.")
    monkeypatch.setattr(
        SearchService,
        "semantic_search",
        AsyncMock(side_effect=ExternalServiceError("embeddings", "down")),
    )

    metadata = await _metadata(client, auth_headers, stream)

    assert metadata["search_type"] == "keyword"


@pytest.mark.parametrize("stream", [False, True])
async def test_metadata_does_not_report_a_failed_hyde(client, auth_headers, monkeypatch, stream):
    failing_llm = MagicMock(generate=AsyncMock(side_effect=RuntimeError("down")))
    monkeypatch.setattr("app.core.query_intelligence.hyde.OpenAIClient", lambda **_: failing_llm)

    metadata = await _metadata(client, auth_headers, stream)

    assert metadata["hyde_used"] is False


def _helper_llm(content):
    return lambda **_: MagicMock(generate=AsyncMock(return_value=SimpleNamespace(content=content)))


@pytest.mark.parametrize("stream", [False, True])
async def test_metadata_reports_expansion_and_compression(
    client, auth_headers, monkeypatch, stream
):
    package = "app.core.query_intelligence"
    monkeypatch.setattr(f"{package}.multi_query.OpenAIClient", _helper_llm('["a", "b"]'))
    monkeypatch.setattr(f"{package}.compressor.OpenAIClient", _helper_llm("NOT_RELEVANT"))

    metadata = await _metadata(
        client, auth_headers, stream, "Why did the payment service fail last week?"
    )

    assert metadata["multi_query_used"] is True
    assert metadata["compression_used"] is True
    assert metadata["hyde_used"] is False
    assert metadata["chunks_retrieved"] == 0  # Compression removed every chunk


@pytest.mark.parametrize("stream", [False, True])
async def test_metadata_reports_the_rewritten_query(client, auth_headers, monkeypatch, stream):
    monkeypatch.setattr(
        "app.core.query_intelligence.rewriter.OpenAIClient", _helper_llm("What is ERR-4021?")
    )

    metadata = await _metadata(client, auth_headers, stream, "What is that error?")

    assert metadata["rewritten_query"] == "What is ERR-4021?"


async def test_hybrid_search_keeps_the_filter_when_embeddings_are_down(
    db_session, test_user, add_document, monkeypatch
):
    wanted = await add_document("Error Codes", "ERR-4021 means the payment timed out.")
    await add_document("Old Codes", "ERR-4021 was not used.")
    monkeypatch.setattr(
        SearchService,
        "semantic_search",
        AsyncMock(side_effect=ExternalServiceError("embeddings", "down")),
    )

    results = await SearchService(db_session).hybrid_search(
        QUESTION, test_user["tenant"].id, document_ids=[wanted.id]
    )

    assert [result.document_id for result in results.results] == [str(wanted.id)]


@pytest.mark.parametrize("search_mode", ["keyword", "hybrid"])
async def test_search_api_applies_the_document_filter(
    client, auth_headers, add_document, search_mode
):
    wanted = await add_document("Error Codes", "ERR-4021 means the payment timed out.")
    await add_document("Old Codes", "ERR-4021 was not used.")

    response = await client.post(
        "/api/v1/search",
        json={"query": QUESTION, "search_mode": search_mode, "document_ids": [str(wanted.id)]},
        headers=auth_headers,
    )

    assert response.status_code == 200
    titles = [result["document_title"] for result in response.json()["results"]]
    assert "Error Codes" in titles
    assert "Old Codes" not in titles
