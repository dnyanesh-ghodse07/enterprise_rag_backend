"""Shared counters for fixed rate-limit windows."""

from sqlalchemy import BigInteger, Column, Index, String, Table

from app.models.base import Base

rate_limit_counters = Table(
    "rate_limit_counters",
    Base.metadata,
    Column("bucket", String, primary_key=True),
    Column("identity", String, primary_key=True),
    Column("expires_at", BigInteger, primary_key=True),
    Column("hits", BigInteger, nullable=False),
    Index("ix_rate_limit_counters_expires_at", "expires_at"),
)
