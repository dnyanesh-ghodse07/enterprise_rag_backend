"""
Integration tests for the authentication API.

These tests verify the full auth flow:
- Registration
- Login
- Token validation
- Protected route access
"""

import pytest
from httpx import AsyncClient


@pytest.mark.integration
class TestRegistration:
    """Test user registration."""

    @pytest.mark.asyncio
    async def test_register_success(self, client: AsyncClient):
        """Test successful user registration."""
        response = await client.post(
            "/api/v1/auth/register",
            json={
                "email": "new@example.com",
                "password": "SecurePassword123",
                "full_name": "New User",
                "tenant": {"name": "New Corp", "slug": "new-corp"},
            },
        )

        assert response.status_code == 201
        data = response.json()
        assert "access_token" in data
        assert "refresh_token" in data

    @pytest.mark.asyncio
    async def test_register_duplicate_email(self, client: AsyncClient, test_user):
        """Test that duplicate email is rejected."""
        response = await client.post(
            "/api/v1/auth/register",
            json={
                "email": test_user["email"],
                "password": "SecurePassword123",
                "full_name": "Duplicate User",
                "tenant": {"name": "New Corp", "slug": "new-corp"},
            },
        )

        assert response.status_code == 422
        assert response.json()["error"]["details"]["field"] == "email"

    @pytest.mark.asyncio
    async def test_register_weak_password(self, client: AsyncClient):
        """Test that weak password is rejected."""
        response = await client.post(
            "/api/v1/auth/register",
            json={
                "email": "weak@example.com",
                "password": "123",
                "full_name": "Weak Password User",
                "tenant": {"name": "New Corp", "slug": "new-corp"},
            },
        )

        assert response.status_code == 422


@pytest.mark.integration
class TestLogin:
    """Test login and token generation."""

    @pytest.mark.asyncio
    async def test_login_success(self, client: AsyncClient, test_user):
        """Test successful login returns tokens."""
        response = await client.post(
            "/api/v1/auth/login",
            json={
                "email": test_user["email"],
                "password": test_user["password"],
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert "access_token" in data
        assert "refresh_token" in data
        assert data["token_type"] == "bearer"

    @pytest.mark.asyncio
    async def test_login_wrong_password(self, client: AsyncClient, test_user):
        """Test that wrong password is rejected."""
        response = await client.post(
            "/api/v1/auth/login",
            json={
                "email": test_user["email"],
                "password": "wrongpassword",
            },
        )

        assert response.status_code == 401


@pytest.mark.integration
class TestProtectedRoutes:
    """Test that protected routes require authentication."""

    @pytest.mark.asyncio
    async def test_access_without_token(self, client: AsyncClient):
        """Test that unauthenticated requests are rejected."""
        response = await client.get("/api/v1/auth/me")

        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_access_with_valid_token(self, client: AsyncClient, auth_headers):
        """Test that authenticated requests succeed."""
        response = await client.get(
            "/api/v1/auth/me",
            headers=auth_headers,
        )

        assert response.status_code == 200
        data = response.json()
        assert "email" in data


async def test_replaying_rotated_refresh_revokes_replacement(client, test_user):
    login = await client.post(
        "/api/v1/auth/login",
        json={"email": test_user["email"], "password": test_user["password"]},
    )
    assert login.status_code == 200
    original = login.json()["refresh_token"]

    rotated = await client.post("/api/v1/auth/refresh", json={"refresh_token": original})
    assert rotated.status_code == 200
    replacement = rotated.json()["refresh_token"]

    replay = await client.post("/api/v1/auth/refresh", json={"refresh_token": original})
    assert replay.status_code == 401
    rejected = await client.post("/api/v1/auth/refresh", json={"refresh_token": replacement})
    assert rejected.status_code == 401


async def test_logout_invalidates_access_across_refresh_rotation(client, test_user):
    login = await client.post(
        "/api/v1/auth/login",
        json={"email": test_user["email"], "password": test_user["password"]},
    )
    assert login.status_code == 200
    tokens = login.json()
    old_access = {"Authorization": f"Bearer {tokens['access_token']}"}
    rotated = await client.post(
        "/api/v1/auth/refresh", json={"refresh_token": tokens["refresh_token"]}
    )
    assert rotated.status_code == 200
    new_access = {"Authorization": f"Bearer {rotated.json()['access_token']}"}
    assert (await client.get("/api/v1/auth/me", headers=old_access)).status_code == 200
    assert (await client.get("/api/v1/auth/me", headers=new_access)).status_code == 200

    logout = await client.post(
        "/api/v1/auth/logout", json={"refresh_token": tokens["refresh_token"]}
    )
    assert logout.status_code == 200
    assert (await client.get("/api/v1/auth/me", headers=old_access)).status_code == 401
    assert (await client.get("/api/v1/auth/me", headers=new_access)).status_code == 401
