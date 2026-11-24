import httpx
import pytest

from app import main
from app.core.agent.builtin_tools import calculate_expression


def test_calculator_allows_bounded_arithmetic():
    assert calculate_expression("sqrt(81) + 2 ** 3 - max(1, 3)") == 14
    assert calculate_expression("sum((1, 2, 3))") == 6
    with pytest.raises(ValueError, match="too long"):
        calculate_expression("1 " * 140)
    with pytest.raises(ValueError, match="Exponent"):
        calculate_expression("2 ** 101")


async def test_upload_budget_stops_fixed_and_streamed_bodies(monkeypatch):
    settings = main.settings.model_copy(update={"max_upload_size_mb": 1})
    monkeypatch.setattr(main, "settings", settings)
    transport = httpx.ASGITransport(app=main.create_app())
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        length_rejected = await client.post(
            "/api/v1/documents/upload",
            headers={"Content-Length": str(3 * 1024 * 1024)},
            content=b"",
        )
        assert length_rejected.status_code == 413

        async def chunks():
            yield (
                b'--abc\r\nContent-Disposition: form-data; name="file"; filename="file.txt"\r\n\r\n'
            )
            for _ in range(3):
                yield b"x" * (1024 * 1024)
            yield b"\r\n--abc--\r\n"

        streamed = await client.post(
            "/api/v1/documents/upload",
            headers={"Content-Type": "multipart/form-data; boundary=abc"},
            content=chunks(),
        )
        assert streamed.status_code == 413
        assert streamed.json() == length_rejected.json()
        assert streamed.json()["error"]["code"] == "PAYLOAD_TOO_LARGE"


async def test_auth_validation_does_not_echo_credentials():
    transport = httpx.ASGITransport(app=main.create_app())
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/api/v1/auth/register",
            json={
                "email": "test@example.com",
                "password": "example",
                "full_name": "Test",
                "tenant": {"name": "Test Company", "slug": "test-company"},
            },
        )
    assert response.status_code == 422
    assert "example" not in response.text
    error = response.json()["error"]
    assert error["code"] == "VALIDATION_ERROR"
    assert error["details"]["fields"][0]["location"] == ["body", "password"]
