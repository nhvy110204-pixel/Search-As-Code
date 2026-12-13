from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, Optional

from pydantic import BaseModel, Field


class ChatStreamRequest(BaseModel):
    session_id: uuid.UUID = Field(..., description="Existing chat session ID")
    message: str = Field(..., description="User message to stream a response for")
    parent_id: Optional[uuid.UUID] = Field(None, description="Optional parent message for branching")
    client_request_id: Optional[str] = Field(None, max_length=128, description="Client idempotency/debug identifier")
    llm_key_id: Optional[uuid.UUID] = Field(
        None,
        description="Khóa LLM cá nhân (BYOK) dùng cho phiên này; bỏ trống = dùng khóa mặc định hoặc khóa nền tảng",
    )
    reasoning_effort: Optional[str] = Field(
        None,
        max_length=16,
        description="Mức độ suy luận cho lượt này; backend chỉ chuyển tiếp khi model đang dùng chấp nhận mức đó (xem catalog), còn lại bỏ qua",
    )


@dataclass(frozen=True)
class PreparedChatStream:
    run_id: uuid.UUID
    user_id: uuid.UUID
    session_id: uuid.UUID
    user_message_id: uuid.UUID | None
    assistant_message_id: uuid.UUID | None
    messages: list[dict[str, str]]
    sac_task_id: uuid.UUID | None = None
    project_id: uuid.UUID | None = None
    client_request_id: str | None = None
    replay_content: str | None = None
    replay_citations: list[dict[str, Any]] | None = None
    replay_prompt_tokens: int = 0
    replay_completion_tokens: int = 0
    query_hash: Optional[str] = None
    response_language: str = "en"
    conversation_history: list[dict[str, Any]] | None = None
    stage_timings_ms: dict[str, float] = field(default_factory=dict)
    llm_key_id: uuid.UUID | None = None
    reasoning_effort: str | None = None
