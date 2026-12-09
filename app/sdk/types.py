from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator, model_validator


class RetrievalFilters(BaseModel):
    asset_type: Literal["text", "table", "diagram_image"] | None = None
    page_number: StrictInt | list[StrictInt] | None = None
    document_id: str | None = None

    @model_validator(mode="before")
    @classmethod
    def reject_null_filters(cls, value):
        if isinstance(value, dict):
            for key, item in value.items():
                if item is None:
                    raise ValueError(f"{key} filter cannot be null")
        return value

    @field_validator("page_number")
    @classmethod
    def validate_page_numbers(cls, value):
        if isinstance(value, list) and not value:
            raise ValueError("page_number filter list cannot be empty")
        if isinstance(value, int) and value <= 0:
            raise ValueError("page_number must be a positive one-based page number")
        if isinstance(value, list) and any(page <= 0 for page in value):
            raise ValueError("page_number values must be positive one-based page numbers")
        return value

    @field_validator("document_id")
    @classmethod
    def validate_document_id(cls, value):
        if value is None:
            return value
        try:
            return str(UUID(value))
        except (TypeError, ValueError, AttributeError) as exc:
            raise ValueError("document_id must be a valid UUID") from exc

    model_config = ConfigDict(extra="forbid", strict=True)

class SearchHit(BaseModel):
    id: str = Field(description="Unique identifier (e.g., chunk UUID or web URL)")
    title: str = Field(default="", description="Title of the source document or web page")
    content: str = Field(description="Text snippet/content of the search result")
    url: Optional[str] = Field(default=None, description="URL or filepath reference")
    score: float = Field(default=1.0, description="Relevance score (e.g., Qdrant cosine similarity)")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Optional extra metadata fields")

class ExtractionResult(BaseModel):
    matches: bool = Field(default=True, description="Indicates if extraction was successful")
    data: Dict[str, Any] = Field(default_factory=dict, description="Key-value pairs of extracted data")
    confidence: float = Field(default=1.0, description="LLM confidence score (0.0 to 1.0)")
    raw_response: str = Field(default="", description="Raw response text from the LLM")

class SearchQuery(BaseModel):
    query: str
    limit: int = 10


@dataclass(frozen=True)
class FanoutOutcome:
    """Detailed fanout result that keeps partial evidence explicitly marked."""

    hits: List[SearchHit] = field(default_factory=list)
    variant_status: Dict[str, str] = field(default_factory=dict)
    degraded: bool = False
    total_before_dedup: int = 0

    @property
    def status(self) -> str:
        if not self.degraded:
            return "completed"
        return "partial" if self.hits else "failed"


__all__ = [
    "ExtractionResult",
    "FanoutOutcome",
    "RetrievalFilters",
    "SearchHit",
    "SearchQuery",
]
