import logging
from asyncio import gather
from unittest.mock import AsyncMock

from httpx import ASGITransport, AsyncClient

from app import main
from app.config import EnvironmentType, LocalSettings, Settings
from app.core.rate_limit_store import PostgresRateLimitStore, RateLimitUnavailable
from app.main import create_app
from app.middleware import rate_limit


async def test_local_api_allows_a_burst_above_the_deployed_limit(monkeypatch):
    monkeypatch.delenv("RATE_LIMIT_REQUESTS_PER_MINUTE", raising=False)
    local_settings = LocalSettings(_env_file=None)
    deployed_settings = Settings(_env_file=None)
    assert local_settings.rate_limit_requests_per_minute == 300
    assert deployed_settings.rate_limit_requests_per_minute == 60
    monkeypatch.setattr(rate_limit, "settings", local_settings)
    monkeypatch.setattr(rate_limit, "time", lambda: 110.5)

    async with AsyncClient(
        transport=ASGITransport(app=create_app()), base_url="http://test"
    ) as client:
        responses = await gather(*(client.get("/") for _ in range(80)))

    assert all(response.status_code == 200 for response in responses)


async def test_rate_limit_resets_and_reports_time_remaining(monkeypatch, caplog):
    monkeypatch.setenv("RATE_LIMIT_REQUESTS_PER_MINUTE", "2")
    monkeypatch.setattr(rate_limit, "settings", LocalSettings(_env_file=None))
    now = 110.5
    monkeypatch.setattr(rate_limit, "time", lambda: now)
    app = create_app()

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        assert (await client.get("/")).status_code == 200
        assert (await client.get("/")).status_code == 200
        assert (await client.get("/api/v1/health/live")).status_code == 200

        preflight = await client.options(
            "/api/v1/auth/me",
            headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "GET"},
        )
        assert preflight.status_code == 200

        first_rejection = await client.get("/api/v1/auth/me")
        assert first_rejection.status_code == 429
        assert first_rejection.headers["Retry-After"] == "10"
        error = first_rejection.json()["error"]
        assert error["code"] == "RATE_LIMIT_EXCEEDED"
        assert error["details"]["retry_after_seconds"] == 10

        now = 119.9
        assert (await client.get("/")).headers["Retry-After"] == "1"
        warning = (rate_limit.__name__, logging.WARNING, "Rate limit exceeded for 127.0.0.1")
        assert caplog.record_tuples.count(warning) == 1

        async with AsyncClient(
            transport=ASGITransport(app=app, client=("127.0.0.2", 123)), base_url="http://test"
        ) as other_client:
            assert (await other_client.get("/")).status_code == 200

        now = 120
        assert (await client.get("/")).status_code == 200


async def test_production_rate_limits_use_postgres_and_fail_closed(monkeypatch):
    settings = Settings(
        environment=EnvironmentType.PRODUCTION,
        debug=False,
        database_url="postgresql://user:password@db.example.com/cognix",
        qdrant_url="https://vectors.example.com",
        secret_key="example-signing-key-1234567890abcdef",
        openai_api_key="example-key",
        storage_backend="local",
        _env_file=None,
    )
    monkeypatch.setattr(main, "settings", settings)
    app = create_app()
    store = app.state.rate_limiter.store
    assert isinstance(store, PostgresRateLimitStore)
    monkeypatch.setattr(store, "increment", AsyncMock(side_effect=RateLimitUnavailable))

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        assert (await client.get("/")).status_code == 503
        assert (await client.get("/api/v1/health/live")).status_code == 200
