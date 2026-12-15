import uuid
from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field

from app.shared.enums import MemoryLayer, MemoryOperation, MemorySurface, MemoryType


class UserMemoryCreateDTO(BaseModel):
    user_id: uuid.UUID
    project_id: Optional[uuid.UUID] = None
    memory_layer: MemoryLayer = MemoryLayer.L3_GLOBAL
    memory_type: MemoryType = MemoryType.FACT
    content: str = Field(min_length=1, max_length=500)
    content_hash: str = ""
    embedding_id: uuid.UUID
    source_task_id: Optional[uuid.UUID] = None
    is_active: bool = True

    model_config = ConfigDict(from_attributes=True)


class UserMemoryUpdateDTO(BaseModel):
    content: Optional[str] = Field(default=None, min_length=1, max_length=500)
    content_hash: Optional[str] = None
    embedding_id: Optional[uuid.UUID] = None
    is_active: Optional[bool] = None
    last_accessed_at: Optional[datetime] = None

    model_config = ConfigDict(from_attributes=True)


class UserMemoryResponseDTO(BaseModel):
    id: uuid.UUID
    user_id: uuid.UUID
    project_id: Optional[uuid.UUID] = None
    memory_layer: MemoryLayer = MemoryLayer.L3_GLOBAL
    memory_type: MemoryType
    content: str
    content_hash: str = ""
    is_active: bool = True
    source_task_id: Optional[uuid.UUID] = None
    last_accessed_at: Optional[datetime] = None
    embedding_id: uuid.UUID
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


class UserMemoryUpdateRequestDTO(BaseModel):
    content: str = Field(min_length=1, max_length=500)
    model_config = ConfigDict(from_attributes=True)


class UserMemoryListResponseDTO(BaseModel):
    items: List[UserMemoryResponseDTO]
    total: int
    page: int
    page_size: int


class MemoryEventCreateDTO(BaseModel):
    user_id: uuid.UUID
    project_id: Optional[uuid.UUID] = None
    surface: MemorySurface
    label: str = Field(min_length=1, max_length=200)

    model_config = ConfigDict(from_attributes=True)


class MemoryEventResponseDTO(BaseModel):
    id: uuid.UUID
    user_id: uuid.UUID
    project_id: Optional[uuid.UUID] = None
    surface: MemorySurface
    label: str
    created_at: datetime
    days_ago: int = 0

    model_config = ConfigDict(from_attributes=True)


class MemoryConsolidationOpDTO(BaseModel):
    op: MemoryOperation
    target_id: Optional[uuid.UUID] = None
    layer: Optional[MemoryLayer] = None
    memory_type: Optional[MemoryType] = None
    content: Optional[str] = None
    # delete only: contradicted|superseded|stale|low-signal
    reason: Optional[str] = None

    model_config = ConfigDict(from_attributes=True)


class MemoryRecallContextDTO(BaseModel):
    """3-layer recall bundle injected (as separate blocks) by the planner."""
    l1_recent: List[MemoryEventResponseDTO] = Field(default_factory=list)
    l2_project: List[str] = Field(default_factory=list)
    l3_global: List[str] = Field(default_factory=list)
    explicit_preferences: Optional[dict] = None

    model_config = ConfigDict(from_attributes=True)
