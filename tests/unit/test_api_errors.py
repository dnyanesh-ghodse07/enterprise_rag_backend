import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import httpx
import pytest
from fastapi.responses import FileResponse

from app import main
from app.api.deps import get_current_user
from app.api.v1 import chat, health, search
from app.core.database import get_session
from app.core.exceptions import NotFoundError


@pytest.fixture
def api():
    return main.create_app()


@pytest.fixture
async def http_client(api):
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api), base_url="http://test"
    ) as client:
        yield client


@pytest.mark.parametrize(
    ("method", "path", "status", "code", "response_header"),
    [
        ("GET", "/missing", 404, "NOT_FOUND", None),
        ("POST", "/", 405, "METHOD_NOT_ALLOWED", ("allow", "GET")),
        ("GET", "/api/v1/auth/me", 401, "AUTHENTICATION_REQUIRED", ("www-authenticate", "Bearer")),
    ],
)
async def test_framework_errors(http_client, method, path, status, code, response_header):
    response = await http_client.request(method, path)
    assert response.status_code == status
    error = response.json()["error"]
    assert error["code"] == code
    assert error["message"]
    assert error["details"] == {}
    if response_header:
        header, value = response_header
        assert response.headers[header] == value


async def test_unexpected_error_is_safe_and_has_cors(monkeypatch):
    origin = "https://frontend.example"
    monkeypatch.setattr(
        main, "settings", main.settings.model_copy(update={"allowed_origins": [origin]})
    )
    api = main.create_app()

    @api.get("/broken")
    async def broken():
        raise RuntimeError("private upstream data")

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api), base_url="http://test"
    ) as client:
        response = await client.get("/broken", headers={"Origin": origin})
        rejected = await client.options(
            "/broken",
            headers={"Origin": "https://other.example", "Access-Control-Request-Method": "GET"},
        )

    assert response.status_code == 500
    assert response.headers["access-control-allow-origin"] == origin
    assert response.json()["error"]["code"] == "INTERNAL_ERROR"
    assert "private upstream data" not in response.text
    assert rejected.status_code == 400
    assert rejected.json()["error"]["code"] == "CORS_PREFLIGHT_REJECTED"


async def test_file_range_error_preserves_content_range(api, http_client, tmp_path):
    file = tmp_path / "file.txt"
    file.write_text("test")

    @api.get("/file")
    async def serve_file():
        return FileResponse(file)

    response = await http_client.get("/file", headers={"Range": "bytes=8-9"})
    assert response.status_code == 416
    assert response.headers["content-range"] == "bytes */4"
    assert response.json()["error"]["code"] == "RANGE_NOT_SATISFIABLE"
    partial = await http_client.get("/file", headers={"Range": "bytes=0-1"})
    assert (partial.status_code, partial.content) == (206, b"te")


async def test_search_stats_reports_upstream_failure(api, http_client, monkeypatch):
    vector_db = SimpleNamespace(
        get_collection_info=AsyncMock(side_effect=RuntimeError("private upstream data")),
        client=SimpleNamespace(close=AsyncMock()),
    )
    api.dependency_overrides[get_current_user] = lambda: object()
    monkeypatch.setattr(search, "QdrantService", lambda: vector_db)

    response = await http_client.get("/api/v1/search/stats")
    assert response.status_code == 502
    assert response.json()["error"]["code"] == "EXTERNAL_SERVICE_ERROR"
    assert "private upstream data" not in response.text
    vector_db.client.close.assert_awaited_once()


async def test_failed_readiness_includes_dependency_checks(http_client, monkeypatch):
    monkeypatch.setattr(health, "engine", SimpleNamespace(connect=Mock(side_effect=OSError)))
    monkeypatch.setattr(
        health.httpx.AsyncClient, "get", AsyncMock(side_effect=httpx.ConnectError("unavailable"))
    )
    monkeypatch.setattr(health, "get_storage", lambda: SimpleNamespace(check_ready=AsyncMock()))

    response = await http_client.request("GET", "/api/v1/health/ready")
    assert response.status_code == 503
    error = response.json()["error"]
    assert error["code"] == "SERVICE_NOT_READY"
    assert error["details"]["checks"] == {
        "database": "unavailable",
        "qdrant": "unavailable",
        "storage": "connected",
    }


async def test_chat_stream_ends_with_structured_error(api, http_client, monkeypatch):
    async def failing_stream(**_kwargs):
        yield 'data: {"type": "token", "content": "partial"}\n\n'
        raise NotFoundError("Document", "test")

    api.dependency_overrides[get_current_user] = lambda: SimpleNamespace(
        id=uuid4(), tenant_id=uuid4()
    )
    api.dependency_overrides[get_session] = lambda: None
    monkeypatch.setattr(chat, "RAGService", lambda _db: SimpleNamespace(ask_stream=failing_stream))

    response = await http_client.post(
        "/api/v1/chat/ask", json={"question": "Summarize the document", "stream": True}
    )
    assert response.status_code == 200
    events = [
        json.loads(line.removeprefix("data: ")) for line in response.text.splitlines() if line
    ]
    assert [event["type"] for event in events] == ["token", "error"]
    assert events[-1]["error"]["code"] == "DOCUMENT_NOT_FOUND"


def test_openapi_uses_the_shared_error_schema(api):
    responses = api.openapi()["paths"]["/api/v1/auth/login"]["post"]["responses"]
    error_schema = {"$ref": "#/components/schemas/ErrorResponse"}
    assert responses["422"]["content"]["application/json"]["schema"] == error_schema
    assert responses["default"]["content"]["application/json"]["schema"] == error_schema
