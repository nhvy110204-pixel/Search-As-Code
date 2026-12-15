from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import DateTime, ForeignKey, Index, Integer, String, Text, func, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from .base import Base, UUIDMixin


class AgentToolCall(UUIDMixin, Base):
    """Durable audit row for one agent tool invocation.

    Written by ``ToolCallAuditService`` when the agent-tools refactor lands:
    one row inserted at call start (status ``started``) and settled with the
    outcome (``completed``/``failed``/``blocked``/``skipped``). Summaries are
    bounded and redacted by the writer — never store secrets or full payloads.
    Runs survive independently: ``run_id`` uses SET NULL so audit history is
    not lost when a stream-run row is purged.
    """

    __tablename__ = "agent_tool_calls"

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False, index=True
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    run_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("chat_stream_runs.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    task_id: Mapped[uuid.UUID | None] = mapped_column(nullable=True, index=True)
    user_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=True, index=True
    )
    project_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("projects.id", ondelete="SET NULL"), nullable=True, index=True
    )

    tool_name: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    tool_mode: Mapped[str] = mapped_column(
        String(20), nullable=False, default="pipeline", server_default=text("'pipeline'")
    )
    batch_id: Mapped[uuid.UUID | None] = mapped_column(nullable=True, index=True)
    call_index: Mapped[int | None] = mapped_column(Integer, nullable=True)

    status: Mapped[str] = mapped_column(
        String(20), nullable=False, default="started", server_default=text("'started'"), index=True
    )
    args_summary: Mapped[dict[str, Any]] = mapped_column(
        JSONB, default=dict, server_default=text("'{}'::jsonb"), nullable=False
    )
    result_summary: Mapped[dict[str, Any]] = mapped_column(
        JSONB, default=dict, server_default=text("'{}'::jsonb"), nullable=False
    )
    error_type: Mapped[str | None] = mapped_column(String(100), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    duration_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    input_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    output_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    cached_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    attempt: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )

    __table_args__ = (
        Index("idx_agent_tool_calls_run_created", "run_id", "created_at"),
        Index("idx_agent_tool_calls_tool_created", "tool_name", "created_at"),
        Index("idx_agent_tool_calls_user_created", "user_id", "created_at"),
        Index("idx_agent_tool_calls_batch_order", "batch_id", "call_index"),
    )
