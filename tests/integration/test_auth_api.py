"""
Integration tests for the authentication API.

These tests verify the full auth flow:
- Registration
- Login
- Token validation
- Protected route access
"""

import pytest
import pytest_asyncio
from httpx import AsyncClient


@pytest.mark.integration
class TestRegistration:
    """Test user registration."""
    
    @pytest.mark.asyncio
    async def test_register_success(self, client: AsyncClient):
        """Test successful user registration."""
        response = await client.post("/api/v1/auth/register", json={
            "email": "new@example.com",
            "password": "securepassword123",
            "full_name": "New User",
            "tenant_name": "New Corp",
        })
        
        assert response.status_code == 201
        data = response.json()
        assert data["email"] == "new@example.com"
    
    @pytest.mark.asyncio
    async def test_register_duplicate_email(self, client: AsyncClient, test_user):
        """Test that duplicate email is rejected."""
        response = await client.post("/api/v1/auth/register", json={
            "email": test_user["email"],
            "password": "password123",
            "full_name": "Duplicate User",
        })
        
        assert response.status_code == 409
    
    @pytest.mark.asyncio
    async def test_register_weak_password(self, client: AsyncClient):
        """Test that weak password is rejected."""
        response = await client.post("/api/v1/auth/register", json={
            "email": "weak@example.com",
            "password": "123",
            "full_name": "Weak Password User",
        })
        
        assert response.status_code == 422


@pytest.mark.integration
class TestLogin:
    """Test login and token generation."""
    
    @pytest.mark.asyncio
    async def test_login_success(self, client: AsyncClient, test_user):
        """Test successful login returns tokens."""
        response = await client.post(
            "/api/v1/auth/login",
            data={
                "username": test_user["email"],
                "password": test_user["password"],
            },
            headers={"Content-Type": "application/x-www-form-urlencoded"},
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
            data={
                "username": test_user["email"],
                "password": "wrongpassword",
            },
            headers={"Content-Type": "application/x-www-form-urlencoded"},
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
    async def test_access_with_valid_token(
        self, client: AsyncClient, auth_headers
    ):
        """Test that authenticated requests succeed."""
        response = await client.get(
            "/api/v1/auth/me",
            headers=auth_headers,
        )
        
        assert response.status_code == 200
        data = response.json()
        assert "email" in data
