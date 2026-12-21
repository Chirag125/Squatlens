
from typing import Literal

from pydantic import BaseModel, Field


JobState = Literal[
    "queued",
    "processing",
    "completed",
    "failed",
]

ProcessingStage = Literal[
    "queued",
    "validating_video",
    "pose_estimation",
    "barbell_tracking",
    "repetition_analysis",
    "evidence_construction",
    "temporal_analysis",
    "keyframe_extraction",
    "retrieval",
    "assessment",
    "validation",
    "saving_results",
    "completed",
    "failed",
]


class AnalysisOptions(BaseModel):

    tracking_mode: Literal[
        "detection",
        "hybrid",
    ] = "hybrid"

    retrieval_mode: Literal[
        "none",
        "semantic",
        "structured",
        "hybrid",
    ] = "hybrid"

    include_visual: bool = True


class JobCreated(BaseModel):

    job_id: str
    status: JobState
    message: str
    status_url: str


class JobStatus(BaseModel):

    job_id: str

    status: JobState

    stage: ProcessingStage

    progress: int = Field(
        default=0,
        ge=0,
        le=100,
    )

    message: str

    created_at: str

    updated_at: str

    elapsed_seconds: float = 0.0

    error: str | None = None

    result_url: str | None = None

    warnings: list[str] = Field(
        default_factory=list
    )


class HealthResponse(BaseModel):

    status: str

    application: str

    version: str

    pose_model_available: bool

    retrieval_index_available: bool

    skill_available: bool

    visual_enabled: bool
