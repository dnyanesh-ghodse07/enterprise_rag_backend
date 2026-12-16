"""Questions about the document list are answered from PostgreSQL, not by search."""

import json
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from sqlalchemy import select

from app.models import Document, Tenant
from app.models.conversation import Message
from app.models.document import DocumentStatus

pytestmark = pytest.mark.integration

QUESTION = "What documents do I have?"


@pytest.fixture(autouse=True)
def no_external_services(monkeypatch):
    """Fail the request if it reaches the LLM or the vector search."""
    unexpected = AssertionError("Document list questions must not search or generate")
    llm = MagicMock(
        generate=AsyncMock(side_effect=unexpected),
        stream=MagicMock(side_effect=unexpected),
    )
    search = MagicMock(
        semantic_search=AsyncMock(side_effect=unexpected),
        hybrid_search=AsyncMock(side_effect=unexpected),
        vector_search=AsyncMock(side_effect=unexpected),
    )
    # The query router creates its own clients, which need an API key otherwise.
    monkeypatch.setattr("app.core.llm.openai_client.AsyncOpenAI", MagicMock())
    monkeypatch.setattr("app.core.embeddings.AsyncOpenAI", MagicMock())
    monkeypatch.setattr("app.services.rag_service.OpenAIClient", lambda: llm)
    monkeypatch.setattr("app.services.rag_service.SearchService", lambda _db: search)


def _document(title, tenant_id, **fields):
    return Document(
        **{
            "title": title,
            "filename": f"{title}.txt",
            "mime_type": "text/plain",
            "file_size": 5,
            "storage_key": f"{uuid4()}.txt",
            "checksum": "0" * 64,
            "tenant_id": tenant_id,
            "status": DocumentStatus.READY,
            **fields,
        }
    )


def _assert_processed_by_database(metadata):
    assert metadata.pop("total_time_ms") >= 0
    assert metadata == {
        "tokens": {"input": 0, "output": 0, "total": 0, "cost_estimate_usd": 0.0},
        "model": None,
        "query_type": "meta",
        "rewritten_query": None,
        "search_type": None,
        "chunks_retrieved": 0,
        "multi_query_used": False,
        "hyde_used": False,
        "compression_used": False,
    }


async def _ask(client, headers, stream):
    """Return the answer and conversation ID from either response mode."""
    response = await client.post(
        "/api/v1/chat/ask",
        json={"question": QUESTION, "stream": stream},
        headers=headers,
    )
    assert response.status_code == 200
    if not stream:
        body = response.json()
        assert body["sources"] == []
        _assert_processed_by_database(body["metadata"])
        return body["answer"], body["conversation_id"]

    events = [
        json.loads(line.removeprefix("data: "))
        for line in response.text.splitlines()
        if line
    ]
    assert [event["type"] for event in events] == ["plan", "token", "done"]
    assert events[0]["query_type"] == "meta"
    _assert_processed_by_database(events[2]["metadata"])
    return events[1]["content"], events[2]["conversation_id"]


@pytest.mark.parametrize("stream", [False, True])
async def test_lists_only_active_documents_of_the_tenant(
    client, auth_headers, db_session, test_user, stream
):
    other_tenant = Tenant(name="Other Organization", slug=f"other-{uuid4().hex}")
    db_session.add(other_tenant)
    await db_session.flush()
    tenant_id = test_user["tenant"].id
    db_session.add_all(
        [
            _document("Travel Policy", tenant_id),
            _document("Q4 Report", tenant_id, status=DocumentStatus.PROCESSING),
            _document("Deleted Memo", tenant_id, is_active=False),
            _document("Competitor Secrets", other_tenant.id),
        ]
    )
    await db_session.flush()

    answer, conversation_id = await _ask(client, auth_headers, stream)

    lines = answer.splitlines()
    assert lines[0] == "You have 2 documents:"
    assert set(lines[2:]) == {"- Travel Policy", "- Q4 Report (processing)"}

    messages = await db_session.execute(
        select(Message.role, Message.content).where(
            Message.conversation_id == conversation_id
        )
    )
    assert {tuple(row) for row in messages} == {("user", QUESTION), ("assistant", answer)}


@pytest.mark.parametrize("stream", [False, True])
async def test_says_when_there_are_no_documents(client, auth_headers, stream):
    answer, _ = await _ask(client, auth_headers, stream)

    assert answer == "You don't have any documents yet. Upload one to get started."


async def test_long_list_reports_the_full_total(client, auth_headers, db_session, test_user):
    tenant_id = test_user["tenant"].id
    db_session.add_all([_document(f"Document {i}", tenant_id) for i in range(51)])
    await db_session.flush()

    answer, _ = await _ask(client, auth_headers, stream=False)

    assert answer.splitlines()[0] == "You have 51 documents. Here are the 50 most recent:"
    assert answer.count("\n- ") == 50
