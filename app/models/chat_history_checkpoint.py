from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import CheckConstraint, DateTime, ForeignKey, Index, Integer, String, Text, func
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column

from .base import Base


class ChatHistoryCheckpoint(Base):
    """Derived LLM compaction checkpoint for one chat session (1 row/session).

    Plain ``Base`` (no ``AIEntityMixin``): this is a derived cache keyed by
    session, not an audited entity — no soft-delete, no JSONB metadata.
    """

    __tablename__ = "chat_history_checkpoints"

    session_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("chat_sessions.id", ondelete="CASCADE"),
        primary_key=True,
        nullable=False,
    )
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    # No FK by design: hard-deleting a covered message must not break the
    # checkpoint; readers only compare this id against their older span.
    covered_through_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), nullable=False
    )
    covered_count: Mapped[int] = mapped_column(Integer, nullable=False)
    version: Mapped[str] = mapped_column(String(32), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    __table_args__ = (
        CheckConstraint(
            "char_length(summary) <= 16000", name="summary_max_length"
        ),
        Index("ix_chat_history_checkpoints_updated_at", "updated_at"),
    )
