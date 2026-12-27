from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal, Optional, Protocol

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
    citation_mode: Optional[str] = Field(
        None,
        pattern=r"^(off|verified)$",
        description="Chế độ trích dẫn cho lượt này: 'off' bỏ vòng kiểm chứng citation bằng LLM (vẫn giữ marker/panel nguồn và checker thuần code), 'verified' bật toàn bộ verify+retry; bỏ trống = mặc định cấu hình máy chủ (CITATION_MODE_DEFAULT). Frontend gửi trường cấu trúc này mỗi lượt (backend không parse tiền tố lệnh trong nội dung tin nhắn)",
    )
    command: Optional[str] = Field(
        None,
        pattern=r"^(explain|compare|find|table|sac|plan|compact)$",
        description="Lệnh người dùng chọn cho lượt này (backend là nguồn sự thật qua GET /chat/commands); bỏ trống = trả lời thường. Frontend gửi trường cấu trúc này mỗi lượt (backend không parse tiền tố lệnh trong nội dung tin nhắn)",
    )
    commands: Optional[list[Literal["explain", "compare", "find", "table", "sac", "plan", "compact"]]] = Field(
        None,
        max_length=3,
        description="Danh sách lệnh gộp cho lượt này (tối đa 3, khử trùng và sắp theo thứ tự registry ở backend); ưu tiên hơn 'command' đơn lẻ khi được gửi",
    )
    mode: Optional[str] = Field(
        None,
        max_length=32,
        description="Mode của lượt này (backend là nguồn sự thật qua GET /users/me/preferences; ví dụ 'normal', 'plan'). Mode lạ hoặc chưa khả dụng bị bỏ qua và lượt rơi về mode mặc định (fail-closed)",
    )
    resume_after_event_id: Optional[int] = Field(
        None,
        ge=0,
        description="Cursor của client khi nối lại stream bị ngắt: bỏ qua các sự kiện SSE có id nhỏ hơn hoặc bằng giá trị này",
    )


class ResumableStreamAttachment(Protocol):
    """Structural view of an in-process resumable stream attachment.

    Declared at the DTO layer so ``PreparedChatStream`` can reference an
    attachment without importing the Tier-5 runtime implementation
    (``app.services.chat.stream_registry.StreamAttachment`` satisfies this
    protocol structurally). Only the attributes the consumer reads are
    part of the contract.
    """

    events: list[dict[str, str]]
    finished: asyncio.Event
    updated: asyncio.Event
    consumers: int
    last_active_at: float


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
    # Resolved citation mode ("off"|"verified") attached by prepare_stream;
    # None only for direct/legacy constructors, which keep the pre-slice-F
    # behaviour (missing-key compat in pipeline/loop).
    citation_mode: str | None = None
    # Resolved (available) command id for this turn (slice G), attached by
    # prepare_stream; None for no command / legacy constructors.
    command: str | None = None
    # All resolved available command ids for this turn, in registry order
    # (multi-command merge); empty for no command / legacy constructors.
    commands: list[str] = field(default_factory=list)
    # Slice H: the user's stored preferences that gate this turn — canonical
    # tool names disabled in settings (removed from the model-visible mount
    # in tool_calling; the internal pipeline mount is unaffected), command
    # ids disabled in settings (treated as if never sent), and the user's
    # citation-mode default (a resolve tier below the command hint).
    disabled_tools: list[str] = field(default_factory=list)
    disabled_commands: list[str] = field(default_factory=list)
    citation_mode_default: str | None = None
    # Canonical mode id requested for this turn (None = no explicit per-turn
    # mode; the mode router falls back to the session/settings default).
    mode: str | None = None
    # Set only on the idempotent-resume path: the in-process attachment of
    # the still-running native stream this connection reattaches to.
    resume_attachment: ResumableStreamAttachment | None = None
    resume_after_event_id: int = 0
    # Durable-journal paths (restart / other-worker resume): replay these
    # persisted SSE events verbatim, or poll the journal live by run id.
    replay_events: list[dict[str, str]] | None = None
    db_resume_run_id: str | None = None
    # Follow-up classification for this turn ("meta" short-circuits the
    # retrieval pipeline in _stream_events_inner; "rewrite" already
    # replaced messages[-1] in prepare_stream). None = direct/standalone.
    followup_mode: str | None = None
    followup_rewritten_query: str | None = None
    # Scope gate for mode Thường ("chat"): non-None only when this turn is
    # scope-blocked (followup_mode="scope_blocked"); the stream then answers
    # with the fixed refusal and never runs the free loop.
    scope_block_reason: str | None = None
    # Per-project Thường policy resolved in prepare_stream
    # ("off"|"doc_creative"|"research"|"open"); consumed by the FREE_LOOP
    # tool filter + scope system message. None = legacy/direct constructors.
    chat_mode_policy: str | None = None
    scope_decision: dict[str, Any] | None = None
    # Phase A (mode Thường only): recent projector-relevant session
    # events (plain dicts, seq-ascending) loaded in prepare_stream for
    # the free loop's shadow-compare / event-projector cutover. Empty
    # for every other mode and for legacy constructors.
    history_events: list[dict[str, Any]] = field(default_factory=list)
    # Phase B: branch chain (conversation order) the preparer selected
    # for this turn, current turn's user parent, and the compaction
    # checkpoint payload to emit once as ``history.checkpoint`` at
    # settle (chat mode only; empty/None for grounded/legacy paths).
    branch_message_ids: list[str] = field(default_factory=list)
    parent_message_id: uuid.UUID | None = None
    history_checkpoint: dict[str, Any] | None = None


# --- Session event log v1 (shadow) lookup -----------------------------------


class SessionEventResponse(BaseModel):
    """One row of the append-only ``session_events`` log."""

    seq: int
    event_type: str
    run_id: uuid.UUID | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime | None = None


class SessionEventsResponse(BaseModel):
    """``GET /chat-sessions/{session_id}/events`` response envelope."""

    session_id: uuid.UUID
    events: list[SessionEventResponse] = Field(default_factory=list)
