from datetime import datetime
from decimal import Decimal
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from app.shared.enums import TaskStatus


class SACTaskCreateDTO(BaseModel):
    user_id: UUID
    project_id: UUID
    directive: str
    status: TaskStatus = TaskStatus.PENDING
    config: dict[str, Any] = Field(default_factory=dict)
    context: dict[str, Any] = Field(default_factory=dict)


class SACTaskUpdateDTO(BaseModel):
    status: TaskStatus | None = None
    total_steps: int | None = None
    total_tokens: int | None = None
    total_duration_ms: int | None = None
    total_cost_usd: Decimal | None = None
    completed_at: datetime | None = None


class SACTaskResponseDTO(BaseModel):
    id: UUID
    user_id: UUID
    project_id: UUID
    directive: str
    status: TaskStatus
    total_steps: int
    total_tokens: int
    total_duration_ms: int
    total_cost_usd: Decimal
    started_at: datetime | None = None
    completed_at: datetime | None = None
    model_config = ConfigDict(from_attributes=True)


class SDKOperationCreateDTO(BaseModel):
    task_id: UUID
    turn_number: int
    operation_type: str = Field(max_length=50)
    input_params: dict[str, Any] = Field(default_factory=dict)
    result_count: int | None = None
    duration_ms: int | None = None
    cost_usd: Decimal | None = None


class SDKOperationResponseDTO(SDKOperationCreateDTO):
    id: UUID
    created_at: datetime
    model_config = ConfigDict(from_attributes=True)


class TaskArtifactCreateDTO(BaseModel):
    task_id: UUID
    file_name: str = Field(max_length=255)
    relative_path: str = Field(max_length=512)
    file_size_bytes: int = Field(ge=0)
    mime_type: str = Field(default="application/octet-stream", max_length=100)
    coverage_score: Decimal | None = None
    confidence_score: Decimal | None = None


class TaskArtifactResponseDTO(TaskArtifactCreateDTO):
    id: UUID
    created_at: datetime
    model_config = ConfigDict(from_attributes=True)
