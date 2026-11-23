"""PostgreSQL-backed counters shared by API replicas."""

import logging
from asyncio import sleep, timeout

from asyncpg import PostgresError
from sqlalchemy import Integer, bindparam, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncEngine

logger = logging.getLogger(__name__)

# The database clock gives all replicas the same UTC window boundaries.
_INCREMENT = text("""
    INSERT INTO rate_limit_counters (bucket, identity, expires_at, hits)
    VALUES (
        :bucket,
        :identity,
        (CAST(FLOOR(EXTRACT(EPOCH FROM statement_timestamp()) / :seconds) AS bigint) + 1)
            * :seconds,
        1
    )
    ON CONFLICT (bucket, identity, expires_at)
    DO UPDATE SET hits = rate_limit_counters.hits + 1
    RETURNING hits,
        CAST(CEIL(expires_at - EXTRACT(EPOCH FROM statement_timestamp())) AS integer)
""").bindparams(bindparam("seconds", type_=Integer))

_PRUNE_BATCH_SIZE = 1000
_PRUNE = text("""
    DELETE FROM rate_limit_counters
    WHERE (bucket, identity, expires_at) IN (
        SELECT bucket, identity, expires_at FROM rate_limit_counters
        WHERE expires_at < CAST(FLOOR(EXTRACT(EPOCH FROM statement_timestamp())) AS bigint) - 60
        ORDER BY expires_at
        LIMIT :batch_size
        FOR UPDATE SKIP LOCKED
    )
""").bindparams(batch_size=_PRUNE_BATCH_SIZE)


class RateLimitUnavailable(Exception):
    """A shared counter could not be updated."""


class PostgresRateLimitStore:
    def __init__(self, engine: AsyncEngine) -> None:
        self.engine = engine

    async def increment(self, bucket: str, identity: str, seconds: int) -> tuple[int, int]:
        try:
            async with timeout(5), self.engine.begin() as connection:
                result = await connection.execute(
                    _INCREMENT, {"bucket": bucket, "identity": identity, "seconds": seconds}
                )
                count, retry_after = result.one()
        except (PostgresError, SQLAlchemyError, OSError) as exc:
            raise RateLimitUnavailable from exc
        return count, retry_after

    async def prune_expired(self) -> int:
        async with timeout(5), self.engine.begin() as connection:
            result = await connection.execute(_PRUNE)
        return result.rowcount

    async def prune_periodically(self) -> None:
        while True:
            try:
                deleted = await self.prune_expired()
            except (PostgresError, SQLAlchemyError, OSError) as exc:
                logger.warning("Rate-limit counter cleanup failed (%s)", type(exc).__name__)
                deleted = 0
            await sleep(1 if deleted == _PRUNE_BATCH_SIZE else 60)
