import uuid
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field


class AgentToolCallCreateDTO(BaseModel):
    run_id: Optional[uuid.UUID] = None
    task_id: Optional[uuid.UUID] = None
    user_id: Optional[uuid.UUID] = None
    project_id: Optional[uuid.UUID] = None
    tool_name: str = Field(min_length=1, max_length=100)
    tool_mode: str = "pipeline"
    batch_id: Optional[uuid.UUID] = None
    call_index: Optional[int] = None
    status: str = "started"
    args_summary: dict[str, Any] = Field(default_factory=dict)
    result_summary: dict[str, Any] = Field(default_factory=dict)
    attempt: int = 0


class AgentToolCallUpdateDTO(BaseModel):
    status: Optional[str] = None
    result_summary: Optional[dict[str, Any]] = None
    error_type: Optional[str] = None
    error_message: Optional[str] = None
    duration_ms: Optional[int] = None
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    attempt: Optional[int] = None


class AgentToolCallResponseDTO(BaseModel):
    id: uuid.UUID
    run_id: Optional[uuid.UUID] = None
    task_id: Optional[uuid.UUID] = None
    user_id: Optional[uuid.UUID] = None
    project_id: Optional[uuid.UUID] = None
    tool_name: str
    tool_mode: str
    batch_id: Optional[uuid.UUID] = None
    call_index: Optional[int] = None
    status: str
    args_summary: dict[str, Any] = Field(default_factory=dict)
    result_summary: dict[str, Any] = Field(default_factory=dict)
    error_type: Optional[str] = None
    error_message: Optional[str] = None
    duration_ms: Optional[int] = None
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    attempt: int = 0

    model_config = ConfigDict(from_attributes=True)
