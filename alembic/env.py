"""
Alembic migration environment configuration.
"""

import asyncio

from sqlalchemy import pool
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import create_async_engine

from alembic import context
from app.config import get_settings
from app.models import Base

settings = get_settings()
database_url = settings.sqlalchemy_database_url
target_metadata = Base.metadata

if context.get_x_argument(as_dictionary=True).get("local_only") == "true":
    host = database_url.query.get("host", database_url.host)
    if host not in ("localhost", "127.0.0.1", "::1"):
        raise SystemExit(
            "Automatic local migrations require a loopback DATABASE_URL. "
            "Use make db-migrate for a remote database."
        )


def run_migrations_offline() -> None:
    context.configure(
        url=database_url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection: Connection) -> None:
    context.configure(connection=connection, target_metadata=target_metadata)
    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    engine = create_async_engine(
        database_url,
        connect_args=settings.sqlalchemy_database_connect_args,
        poolclass=pool.NullPool,
    )
    try:
        async with engine.connect() as connection:
            await connection.run_sync(do_run_migrations)
    finally:
        await engine.dispose()


def run_migrations_online() -> None:
    connection = context.config.attributes.get("connection")
    if connection is not None:
        do_run_migrations(connection)
    else:
        asyncio.run(run_async_migrations())


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
