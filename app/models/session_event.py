from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Optional

from sqlalchemy import BigInteger, DateTime, ForeignKey, Index, Integer, String, UniqueConstraint, func, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from .base import Base, UUIDMixin


class SessionEvent(UUIDMixin, Base):
    """Append-only durable session event log (shadow v1).

    One ordered row per event in a chat session; ``seq`` is a per-session
    monotonically increasing sequence assigned inside the writer's
    transaction (see ``app/services/chat/session_events.py``). This table
    is written alongside — never instead of — ``chat_messages``; the
    projector that derives messages from it is a later step
    (``docs/normal-free-loop-pattern.md`` §6).

    Plain ``Base`` + ``UUIDMixin`` only (no ``AIEntityMixin``): an immutable
    accumulating log has no soft-delete and no audit-metadata column.

    ``run_id`` deliberately has no FK: deleting a stream run must never
    break or cascade-delete the historical log; it is an indexed
    correlation id only.
    """

    __tablename__ = "session_events"

    session_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("chat_sessions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    # No FK by design (see class docstring).
    run_id: Mapped[Optional[uuid.UUID]] = mapped_column(nullable=True, index=True)
    seq: Mapped[int] = mapped_column(BigInteger, nullable=False)
    event_type: Mapped[str] = mapped_column(String(64), nullable=False)
    payload: Mapped[dict[str, Any]] = mapped_column(
        JSONB, default=dict, server_default=text("'{}'::jsonb"), nullable=False
    )
    schema_version: Mapped[int] = mapped_column(
        Integer, default=1, server_default=text("1"), nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    __table_args__ = (
        UniqueConstraint(
            "session_id", "seq", name="uq_session_events_session_id_seq"
        ),
        Index("ix_session_events_session_event_type", "session_id", "event_type"),
        Index("ix_session_events_created_at", "created_at"),
        Index(
            "ix_session_events_payload_message_id",
            text("(payload ->> 'message_id')"),
        ),
        Index(
            "ix_session_events_payload_covered_through_id",
            text("(payload ->> 'covered_through_id')"),
        ),
    )
