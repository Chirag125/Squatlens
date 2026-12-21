from typing import Literal

from pydantic import BaseModel, ConfigDict


Verdict = Literal[
    "meets",
    "does_not_meet",
    "cannot_assess",
]

VisualAssessability = Literal[
    "clear",
    "partial",
    "occluded",
    "unsuitable_view",
    "unavailable",
]

EvidenceBasis = Literal[
    "numerical",
    "visual",
    "combined",
    "insufficient",
]

Confidence = Literal[
    "high",
    "medium",
    "low",
]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class EvidenceReference(StrictModel):
    measurement_names: list[str]
    frame_ids: list[int]
    chunk_ids: list[str]


class CriterionAssessment(StrictModel):
    criterion_id: str

    verdict: Verdict
    visual_assessability: VisualAssessability
    evidence_basis: EvidenceBasis
    confidence: Confidence

    visual_observation: str
    explanation: str
    feedback: str

    evidence: EvidenceReference
    uncertainties: list[str]


class RepetitionAssessment(StrictModel):
    rep_id: int

    findings: list[CriterionAssessment]

    summary: str
    strengths: list[str]
    improvement_priorities: list[str]
    limitations: list[str]