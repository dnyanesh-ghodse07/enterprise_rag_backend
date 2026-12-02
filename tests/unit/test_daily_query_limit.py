from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from fastapi import HTTPException, Request
from httpx import ASGITransport, AsyncClient

from app.api.deps import get_current_user
from app.config import Settings
from app.core.database import get_session
from app.core.vector_store import SearchResults
from app.main import create_app
from app.middleware import rate_limit
from app.models.user import User


@pytest.fixture
def query_app(monkeypatch):
    app = create_app()
    users = {f"Bearer {name}": User(id=uuid4(), tenant_id=uuid4()) for name in ("first", "second")}

    async def current_user(request: Request) -> User:
        user = users.get(request.headers.get("Authorization", ""))
        if user is None:
            raise HTTPException(status_code=401)
        return user

    async def session():
        return None

    app.dependency_overrides[get_current_user] = current_user
    app.dependency_overrides[get_session] = session

    rag = AsyncMock()
    rag.ask.return_value = {"answer": "Example answer"}
    search = AsyncMock()
    search.keyword_search.return_value = SearchResults([], "Example query", 0)
    monkeypatch.setattr("app.api.v1.chat.RAGService", lambda _: rag)
    monkeypatch.setattr("app.api.v1.search.SearchService", lambda _: search)
    return app


async def test_daily_query_cap_can_be_disabled(query_app, monkeypatch):
    monkeypatch.setenv("DAILY_QUERY_IP_LIMIT_ENABLED", "false")
    monkeypatch.setattr(rate_limit, "settings", Settings(_env_file=None))
    headers = {"Authorization": "Bearer first"}

    async with AsyncClient(
        transport=ASGITransport(app=query_app), base_url="http://test"
    ) as client:
        for _ in range(rate_limit.DAILY_QUERY_IP_LIMIT + 1):
            response = await client.post(
                "/api/v1/chat/ask", json={"question": "Example query"}, headers=headers
            )
            assert response.status_code == 200


async def test_daily_queries_share_an_ip_budget_and_reset_at_utc_midnight(query_app, monkeypatch):
    monkeypatch.setenv("DAILY_QUERY_IP_LIMIT_ENABLED", "true")
    monkeypatch.setattr(rate_limit, "settings", Settings(_env_file=None))
    now = 86_399.5
    monkeypatch.setattr(rate_limit, "time", lambda: now)

    def fail_if_started(*args):
        pytest.fail("A query beyond the daily quota started work")

    monkeypatch.setattr("app.api.v1.chat.QueryRouter", fail_if_started)
    monkeypatch.setattr("app.api.v1.agent.AgentService", fail_if_started)
    headers = {"Authorization": "Bearer first"}
    question = {"question": "Example query"}
    query = {"query": "Example query", "search_mode": "keyword"}
    transport = ASGITransport(app=query_app, client=("192.0.2.10", 1234))
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        assert (await client.post("/api/v1/chat/ask", json=question)).status_code == 401
        invalid = await client.post("/api/v1/chat/ask", json={}, headers=headers)
        assert invalid.status_code == 422
        # One slot is left for the second account's search below.
        for _ in range(rate_limit.DAILY_QUERY_IP_LIMIT - 1):
            accepted = await client.post("/api/v1/chat/ask", json=question, headers=headers)
            assert accepted.status_code == 200
        search = await client.post(
            "/api/v1/search", json=query, headers={"Authorization": "Bearer second"}
        )
        assert search.status_code == 200

        for path, payload in (
            ("/api/v1/chat/ask", {**question, "stream": True}),
            ("/api/v1/chat/analyze-query", question),
            ("/api/v1/agent/ask", question),
            ("/api/v1/search", query),
        ):
            blocked = await client.post(path, json=payload, headers=headers)
            assert blocked.status_code == 429
            assert blocked.headers["Retry-After"] == "1"

        for address, status_code in (("::ffff:192.0.2.10", 429), ("192.0.2.11", 200)):
            other_transport = ASGITransport(app=query_app, client=(address, 2345))
            async with AsyncClient(transport=other_transport, base_url="http://test") as other:
                response = await other.post("/api/v1/chat/ask", json=question, headers=headers)
                assert response.status_code == status_code

        now = 86_400
        reset = await client.post("/api/v1/chat/ask", json=question, headers=headers)
        assert reset.status_code == 200
