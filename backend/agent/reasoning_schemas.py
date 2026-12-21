
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
)


class StrictReasoningModel(BaseModel):

    model_config = ConfigDict(
        extra="forbid"
    )


class EvidenceSelection(StrictReasoningModel):

    criterion_id: str

    fact_ids: list[str] = Field(
        min_length=1,
        max_length=3,
    )

    chunk_ids: list[str] = Field(
        min_length=1,
        max_length=2,
    )

    action_id: str


class ReasoningResponse(StrictReasoningModel):

    rep_id: int

    selections: list[EvidenceSelection]
