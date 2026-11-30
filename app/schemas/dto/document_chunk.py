import uuid
import math
from datetime import datetime
from typing import Any, List, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.schemas.dto.source import AssetType, Crop


def _validate_crop(value: Crop | None) -> Crop | None:
    if value is None:
        return None
    if any(not math.isfinite(coordinate) for coordinate in value):
        raise ValueError("crop coordinates must be finite")
    x0, y0, x1, y1 = value
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ValueError("crop must satisfy 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1")
    return value


class DocumentChunkBase(BaseModel):
    content: str = Field(..., description="Nội dung chữ thô của đoạn")
    chunk_hash: str = Field(..., description="SHA-256 hash của chunk content")
    token_count: int = Field(default=0, ge=0, description="Token count của đoạn")


class DocumentChunkCreate(DocumentChunkBase):
    document_id: uuid.UUID = Field(..., description="ID của document cha")
    chunk_index: int = Field(..., ge=0, description="Thứ tự của đoạn trong document")
    embedding_id: uuid.UUID = Field(..., description="Reference đến vector trong Qdrant")
    page_number: Optional[int] = Field(None, ge=0, description="Số trang (nếu applicable)")
    page_index: Optional[int] = Field(None, ge=0, description="Zero-based page index")
    crop: Crop | None = None
    asset_type: AssetType = "text"
    image_refs: list[str] = Field(default_factory=list)
    source_digest: Optional[str] = Field(None, pattern=r"^[0-9a-f]{64}$")
    parser_signature: Optional[str] = Field(None, min_length=1, max_length=64)
    source_schema_version: int = Field(default=1, ge=1)
    meta_data: dict[str, Any] = Field(default_factory=dict, description="Metadata")

    _validate_crop = field_validator("crop")(_validate_crop)


class DocumentChunkUpdate(BaseModel):
    embedding_id: Optional[uuid.UUID] = None
    page_number: Optional[int] = None
    page_index: Optional[int] = Field(None, ge=0)
    crop: Crop | None = None
    asset_type: Optional[AssetType] = None
    image_refs: Optional[list[str]] = None
    source_digest: Optional[str] = Field(None, pattern=r"^[0-9a-f]{64}$")
    parser_signature: Optional[str] = Field(None, min_length=1, max_length=64)
    source_schema_version: Optional[int] = Field(None, ge=1)
    meta_data: Optional[dict[str, Any]] = None

    _validate_crop = field_validator("crop")(_validate_crop)


class DocumentChunkResponse(DocumentChunkBase):
    id: uuid.UUID
    document_id: uuid.UUID
    chunk_index: int
    embedding_id: uuid.UUID
    page_number: Optional[int]
    page_index: Optional[int]
    crop: Crop | None
    asset_type: AssetType
    image_refs: list[str]
    source_digest: Optional[str]
    parser_signature: Optional[str]
    source_schema_version: int
    meta_data: dict[str, Any]
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


class DocumentChunkListResponse(BaseModel):
    items: List[DocumentChunkResponse]
    total: int
    page: int
    page_size: int
