"""
Job model — tracks background processing tasks.

DESIGN:
- A Job represents a unit of background work.
- Jobs go through states: queued → processing → completed/failed.
- Each stage of the pipeline updates the job's progress.
- Failed jobs track retry count and error messages.

STATE MACHINE:
  queued → processing → completed
                    └→ retrying → processing (loop)
                              └→ failed (max retries)
"""

from datetime import datetime
from uuid import UUID

from sqlalchemy import DateTime, ForeignKey, Integer, String, Text, Float, JSON
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import BaseModel


class Job(BaseModel):
    """A background processing job."""
    __tablename__ = "jobs"
    
    # ─── Owner ────────────────────────────────────────────────
    tenant_id: Mapped[UUID] = mapped_column(
        ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    user_id: Mapped[UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
    )
    
    # ─── Job Type ─────────────────────────────────────────────
    job_type: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
        comment="Type of job: 'document_processing', 'bulk_embed', etc.",
    )
    
    # ─── Reference ────────────────────────────────────────────
    document_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("documents.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
        comment="Document being processed (if applicable)",
    )
    document_version: Mapped[int | None] = mapped_column(Integer)
    available_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    lease_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    claim_id: Mapped[UUID | None] = mapped_column()
    
    # ─── Status ───────────────────────────────────────────────
    status: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
        default="queued",
        index=True,
        comment="queued, processing, completed, failed, cancelled",
    )
    
    # ─── Progress ─────────────────────────────────────────────
    current_stage: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True,
        comment="Current pipeline stage: validate, extract, chunk, embed, index",
    )
    progress_percent: Mapped[float] = mapped_column(
        Float,
        default=0.0,
        comment="Overall progress 0-100",
    )
    stage_progress: Mapped[float] = mapped_column(
        Float,
        default=0.0,
        comment="Current stage progress 0-100",
    )
    
    # ─── Results ──────────────────────────────────────────────
    result_data: Mapped[dict | None] = mapped_column(
        JSON,
        nullable=True,
        comment="Job result data (chunks_created, vectors_stored, etc.)",
    )
    
    # ─── Error Handling ───────────────────────────────────────
    error_message: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )
    retry_count: Mapped[int] = mapped_column(
        Integer,
        default=0,
    )
    max_retries: Mapped[int] = mapped_column(
        Integer,
        default=3,
    )
    
    # ─── Metrics ──────────────────────────────────────────────
    processing_time_ms: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
        comment="Total processing time in milliseconds",
    )
    
    def __repr__(self) -> str:
        return f"<Job(id={self.id}, type={self.job_type}, status={self.status})>"
