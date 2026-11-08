"""
Pipeline stages — each stage is a discrete unit of work.

EACH STAGE:
1. Receives input from the previous stage
2. Performs its work
3. Updates job progress
4. Returns output for the next stage
5. Handles its own errors (retry or fail)

CHECKPOINTING:
After each stage completes, progress is saved to the database.
If the pipeline crashes, it can resume from the last checkpoint.
"""

import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.models.jobs import Job

logger = logging.getLogger(__name__)


class StageStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class StageResult:
    """Result from a pipeline stage."""
    status: StageStatus
    data: dict = field(default_factory=dict)
    error: str | None = None
    duration_ms: float = 0


@dataclass 
class PipelineStage:
    """Definition of a pipeline stage."""
    name: str
    description: str
    weight: float = 1.0  # Relative weight for progress calculation


# Define the stages
DOCUMENT_PIPELINE_STAGES = [
    PipelineStage(name="validate", description="Validating document", weight=0.05),
    PipelineStage(name="extract", description="Extracting text", weight=0.30),
    PipelineStage(name="chunk", description="Chunking text", weight=0.10),
    PipelineStage(name="embed", description="Generating embeddings", weight=0.40),
    PipelineStage(name="index", description="Indexing vectors", weight=0.15),
]


class ProgressTracker:
    """
    Tracks and reports pipeline progress.
    
    Updates the Job record in the database
    so the API can report real-time progress.
    """
    
    def __init__(
        self,
        db: AsyncSession,
        job: Job,
        stages: list[PipelineStage],
    ):
        self.db = db
        self.job = job
        self.stages = stages
        self.completed_weight = 0.0
        self.total_weight = sum(s.weight for s in stages)
    
    async def start_stage(self, stage_name: str) -> None:
        """Mark a stage as started."""
        self.job.current_stage = stage_name
        self.job.stage_progress = 0.0
        self.job.status = "processing"
        
        stage = next((s for s in self.stages if s.name == stage_name), None)
        if stage:
            logger.info(f"Job {self.job.id}: Starting stage '{stage.description}'")
        
        await self.db.flush()
    
    async def update_stage_progress(
        self,
        stage_name: str,
        progress: float,  # 0.0 - 1.0
    ) -> None:
        """Update progress within a stage."""
        self.job.stage_progress = progress * 100
        
        # Calculate overall progress
        stage = next((s for s in self.stages if s.name == stage_name), None)
        if stage:
            stage_contribution = (stage.weight / self.total_weight) * progress
            self.job.progress_percent = (
                (self.completed_weight / self.total_weight) + stage_contribution
            ) * 100
        
        await self.db.flush()
    
    async def complete_stage(
        self,
        stage_name: str,
        result_data: dict | None = None,
    ) -> None:
        """Mark a stage as completed."""
        stage = next((s for s in self.stages if s.name == stage_name), None)
        if stage:
            self.completed_weight += stage.weight
        
        self.job.stage_progress = 100.0
        self.job.progress_percent = (self.completed_weight / self.total_weight) * 100
        
        if result_data:
            current = self.job.result_data or {}
            current[stage_name] = result_data
            self.job.result_data = current
        
        logger.info(
            f"Job {self.job.id}: Stage '{stage_name}' completed "
            f"(overall: {self.job.progress_percent:.0f}%)"
        )
        
        await self.db.flush()
    
    async def fail(self, error: str) -> None:
        """Mark the job as failed."""
        self.job.status = "failed"
        self.job.error_message = error
        await self.db.flush()
    
    async def complete(self, processing_time_ms: float) -> None:
        """Mark the job as completed."""
        self.job.status = "completed"
        self.job.progress_percent = 100.0
        self.job.current_stage = "done"
        self.job.processing_time_ms = processing_time_ms
        await self.db.flush()
