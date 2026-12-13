from pydantic import BaseModel, Field


class TranscriptSegment(BaseModel):
    """Validated structure for an individual YouTube transcript segment."""

    text: str = Field(
        min_length=1, description="Spoken text in this transcript segment."
    )

    start: float = Field(
        ge=0, description="Starting timestamp of the segment in seconds."
    )

    duration: float = Field(ge=0, description="Duration of the segment in seconds.")
