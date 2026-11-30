from __future__ import annotations

import math
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.shared.enums import CitationValidationStatus

AssetType = Literal["text", "table", "diagram_image"]
Crop = tuple[float, float, float, float]


class SourceRefResponse(BaseModel):
    document_id: UUID
    chunk_id: UUID | None = None
    source_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    page_index: int | None = Field(default=None, ge=0)
    page_label: str = ""
    parser_signature: str = Field(default="", max_length=64)
    crop: Crop | None = None
    source_schema_version: int = Field(default=1, ge=1)

    @field_validator("crop")
    @classmethod
    def validate_crop(cls, value: Crop | None) -> Crop | None:
        if value is None:
            return None
        x0, y0, x1, y1 = value
        if any(not math.isfinite(coordinate) for coordinate in value):
            raise ValueError("crop coordinates must be finite")
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            raise ValueError("crop must satisfy 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1")
        return value

    model_config = ConfigDict(from_attributes=True)


class CitationPreviewRequest(BaseModel):
    document_id: UUID
    chunk_id: UUID | None = None
    source_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    page_index: int | None = Field(default=None, ge=0)
    crop: Crop | None = None

    @field_validator("crop")
    @classmethod
    def validate_crop(cls, value: Crop | None) -> Crop | None:
        return SourceRefResponse.validate_crop(value)


class AssetMetadataResponse(BaseModel):
    document_id: UUID
    source_digest: str
    page_index: int = Field(ge=0)
    page_number: int = Field(ge=1)
    crop: Crop | None = None
    asset_type: AssetType = "text"
    mime_type: str
    size_bytes: int = Field(ge=1)
    preview_url: str

    model_config = ConfigDict(from_attributes=True)


class CitationPreviewResponse(BaseModel):
    citation_id: str
    document_id: UUID
    chunk_id: UUID | None = None
    title: str
    page_number: int | None = Field(default=None, ge=1)
    source_ref: SourceRefResponse
    preview_text: str
    asset_type: AssetType = "text"
    crop: Crop | None = None
    preview_url: str = ""
    mime_type: str = "image/png"
    image_size_bytes: int = Field(default=0, ge=0)

    model_config = ConfigDict(from_attributes=True)


class EvidenceRecord(BaseModel):
    evidence_id: str = Field(pattern=r"^cit-[0-9a-f]{24}$")
    evidence_index: int = Field(ge=1)
    document_id: UUID
    chunk_id: UUID
    source_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    page_index: int = Field(ge=0)
    page_number: int = Field(ge=1)
    crop: Crop | None = None
    parser_signature: str = Field(min_length=1, max_length=64)
    preview_url: str = Field(min_length=1)
    asset_type: AssetType = "text"
    image_refs: list[str] = Field(default_factory=list)

    @field_validator("crop")
    @classmethod
    def validate_evidence_crop(cls, value: Crop | None) -> Crop | None:
        return SourceRefResponse.validate_crop(value)

    @model_validator(mode="after")
    def validate_page_number(self) -> "EvidenceRecord":
        if self.page_number != self.page_index + 1:
            raise ValueError("page_number must equal page_index + 1")
        return self

    model_config = ConfigDict(from_attributes=True)


class CitationValidationResult(BaseModel):
    citation_marker: str | None = None
    evidence_id: str | None = None
    status: CitationValidationStatus
    reason: str = ""

    model_config = ConfigDict(from_attributes=True)
