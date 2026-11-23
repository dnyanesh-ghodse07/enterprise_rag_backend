import os
from uuid import uuid4

import pytest
from redis.asyncio import Redis

from app.middleware.rate_limit import RateLimiter


async def test_rate_limits_are_shared_across_instances():
    url = os.getenv("TEST_REDIS_URL")
    if not url:
        pytest.skip("Set TEST_REDIS_URL to run the shared rate-limit test")

    bucket = f"test-{uuid4().hex}"
    async with Redis.from_url(url) as first, Redis.from_url(url) as second:
        assert await RateLimiter(first).consume(bucket, "tenant", 1, 3600) is None
        retry_after = await RateLimiter(second).consume(bucket, "tenant", 1, 3600)
        assert retry_after is not None
        assert 1 <= retry_after <= 3600
