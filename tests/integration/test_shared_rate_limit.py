from asyncio import gather
from uuid import uuid4

from sqlalchemy import select

from app.core.rate_limit_store import PostgresRateLimitStore
from app.middleware.rate_limit import RateLimiter
from app.models.rate_limit import rate_limit_counters


async def test_rate_limits_are_shared_across_instances(engine):
    bucket = f"test-{uuid4().hex}"
    limiters = [RateLimiter(PostgresRateLimitStore(engine)) for _ in range(2)]
    # Use a long window so a real clock boundary cannot split the concurrent calls.
    seconds = 2_000_000_000
    results = await gather(
        *(limiters[i % len(limiters)].consume(bucket, "tenant", 4, seconds) for i in range(12))
    )
    assert results.count(None) == 4
    assert all(retry is None or 1 <= retry <= seconds for retry in results)

    restarted = RateLimiter(PostgresRateLimitStore(engine))
    assert await restarted.consume(bucket, "tenant", 4, seconds) is not None
    assert await restarted.consume(bucket, "other-tenant", 4, seconds) is None


async def test_postgres_rate_limit_starts_a_new_window_and_prunes_expired_rows(engine):
    store = PostgresRateLimitStore(engine)
    bucket = f"test-{uuid4().hex}"
    async with engine.begin() as connection:
        await connection.execute(
            rate_limit_counters.insert().values(
                bucket=bucket,
                identity="tenant",
                expires_at=1,
                hits=20,
            )
        )

    count, retry_after = await store.increment(bucket, "tenant", 86_400)
    assert count == 1
    assert 1 <= retry_after <= 86_400
    assert await store.prune_expired() >= 1

    async with engine.connect() as connection:
        hits = await connection.scalars(
            select(rate_limit_counters.c.hits).where(rate_limit_counters.c.bucket == bucket)
        )
        assert hits.all() == [1]
