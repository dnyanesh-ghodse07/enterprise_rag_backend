"""
Shared test fixtures for the entire test suite.

FIXTURES ARE THE FOUNDATION OF GOOD TESTS.

Each fixture provides ONE thing:
  db_session → an isolated database session
  client → an async HTTP test client
  auth_headers → authentication headers for a test user
  mock_openai → a mocked OpenAI client

ISOLATION:
  Every test gets its own database transaction that is
  ROLLED BACK after the test. This means:
  - Tests don't affect each other
  - No cleanup needed
  - Tests can run in any order
  - Tests can run in parallel
"""

import asyncio
from typing import AsyncGenerator
from uuid import uuid4

import pytest
import pytest_asyncio
from httpx import AsyncClient, ASGITransport
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from unittest.mock import AsyncMock, MagicMock, patch

from app.main import app
from app.models.base import BaseModel
from app.core.database import get_session


# ─── Database Fixtures ────────────────────────────────────

# Use SQLite in-memory for tests (fast, isolated)
TEST_DATABASE_URL = "sqlite+aiosqlite:///:memory:"


@pytest.fixture(scope="session")
def event_loop():
    """Create an event loop for the test session."""
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest_asyncio.fixture(scope="session")
async def engine():
    """Create test database engine (once per test session)."""
    engine = create_async_engine(
        TEST_DATABASE_URL,
        echo=False,
    )
    
    # Create all tables
    async with engine.begin() as conn:
        await conn.run_sync(BaseModel.metadata.create_all)
    
    yield engine
    
    # Drop all tables
    async with engine.begin() as conn:
        await conn.run_sync(BaseModel.metadata.drop_all)
    
    await engine.dispose()


@pytest_asyncio.fixture
async def db_session(engine) -> AsyncGenerator[AsyncSession, None]:
    """
    Create an isolated database session for each test.
    
    Uses a transaction that is rolled back after the test,
    ensuring complete isolation between tests.
    """
    session_factory = async_sessionmaker(
        engine, class_=AsyncSession, expire_on_commit=False,
    )
    
    async with session_factory() as session:
        async with session.begin():
            yield session
            # Rollback after each test — complete isolation
            await session.rollback()


# ─── HTTP Client Fixtures ─────────────────────────────────

@pytest_asyncio.fixture
async def client(db_session) -> AsyncGenerator[AsyncClient, None]:
    """
    Async HTTP test client for API endpoint testing.
    
    Overrides the database dependency to use our test session.
    """
    # Override the database dependency
    async def override_get_session():
        yield db_session
    
    app.dependency_overrides[get_session] = override_get_session
    
    transport = ASGITransport(app=app)
    async with AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as ac:
        yield ac
    
    app.dependency_overrides.clear()


# ─── Auth Fixtures ────────────────────────────────────────

@pytest_asyncio.fixture
async def test_user(db_session) -> dict:
    """Create a test user and return user data."""
    from app.models.user import User
    from app.models.tenant import Tenant
    from app.core.security import hash_password
    
    # Create tenant
    tenant = Tenant(
        id=uuid4(),
        name="Test Corp",
        slug="test-corp",
    )
    db_session.add(tenant)
    
    # Create user
    user = User(
        id=uuid4(),
        email="test@example.com",
        hashed_password=hash_password("testpassword123"),
        full_name="Test User",
        tenant_id=tenant.id,
        role="admin",
    )
    db_session.add(user)
    await db_session.flush()
    
    return {
        "id": str(user.id),
        "email": user.email,
        "password": "testpassword123",
        "tenant_id": str(tenant.id),
        "user": user,
        "tenant": tenant,
    }


@pytest_asyncio.fixture
async def auth_headers(test_user) -> dict:
    """Get authentication headers for the test user."""
    from app.core.security import create_access_token
    
    token = create_access_token(
        user_id=test_user["id"],
        tenant_id=test_user["tenant_id"],
    )
    
    return {"Authorization": f"Bearer {token}"}


# ─── Mock Fixtures ────────────────────────────────────────

@pytest.fixture
def mock_openai():
    """
    Mock the OpenAI client.
    
    Provides deterministic responses for testing without API calls.
    """
    with patch("app.core.llm.base.AsyncOpenAI") as mock_class:
        mock_client = AsyncMock()
        mock_class.return_value = mock_client
        
        # Mock chat completion
        mock_completion = MagicMock()
        mock_completion.choices = [
            MagicMock(
                message=MagicMock(
                    content="Based on the Q4 report, revenue was $50 million.",
                    tool_calls=None,
                ),
                finish_reason="stop",
            )
        ]
        mock_completion.usage = MagicMock(
            prompt_tokens=100,
            completion_tokens=50,
            total_tokens=150,
        )
        mock_client.chat.completions.create = AsyncMock(
            return_value=mock_completion
        )
        
        # Mock embeddings
        mock_embedding = MagicMock()
        mock_embedding.data = [
            MagicMock(embedding=[0.1] * 1536)  # Fake 1536-dim vector
        ]
        mock_embedding.usage = MagicMock(total_tokens=50)
        mock_client.embeddings.create = AsyncMock(
            return_value=mock_embedding
        )
        
        yield mock_client


@pytest.fixture
def mock_qdrant():
    """Mock the Qdrant vector database client."""
    with patch("app.core.vector_store.QdrantClient") as mock_class:
        mock_client = MagicMock()
        mock_class.return_value = mock_client
        
        # Mock search results
        mock_client.search.return_value = [
            MagicMock(
                id="chunk-1",
                score=0.95,
                payload={
                    "content": "Q4 revenue was $50 million.",
                    "document_id": "doc-1",
                    "document_title": "Q4 Report",
                    "page_number": 7,
                    "tenant_id": "tenant-1",
                },
            ),
            MagicMock(
                id="chunk-2",
                score=0.87,
                payload={
                    "content": "Revenue grew 3% quarter over quarter.",
                    "document_id": "doc-1",
                    "document_title": "Q4 Report",
                    "page_number": 8,
                    "tenant_id": "tenant-1",
                },
            ),
        ]
        
        # Mock upsert
        mock_client.upsert.return_value = None
        
        yield mock_client
