"""
Integration tests for the Jobs API.
"""

import pytest
import pytest_asyncio
from httpx import AsyncClient
from uuid import uuid4


@pytest.mark.integration
class TestJobsAPI:
    """Test job management endpoints."""
    
    @pytest.mark.asyncio
    async def test_list_jobs_empty(
        self, client: AsyncClient, auth_headers
    ):
        """Test listing jobs when none exist."""
        response = await client.get(
            "/api/v1/jobs",
            headers=auth_headers,
        )
        
        assert response.status_code == 200
        assert response.json() == []
    
    @pytest.mark.asyncio
    async def test_get_nonexistent_job(
        self, client: AsyncClient, auth_headers
    ):
        """Test getting a job that doesn't exist."""
        fake_id = uuid4()
        response = await client.get(
            f"/api/v1/jobs/{fake_id}",
            headers=auth_headers,
        )
        
        assert response.status_code == 404
