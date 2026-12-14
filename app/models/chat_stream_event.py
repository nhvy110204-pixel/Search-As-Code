from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

from sqlalchemy import ForeignKey, Index, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .base import AuditLogMixin, Base

if TYPE_CHECKING:
    from .chat_stream_run import ChatStreamRun


class ChatStreamEvent(AuditLogMixin, Base):
    """Durable SSE event journal row for one chat stream run.

    Every event pumped by ``ChatStreamService`` is persisted here keyed by
    (run_id, seq) where ``seq`` is the SSE event id, so a reconnect can
    replay missed events after a process restart or from another worker
    (the in-memory ``StreamAttachment`` buffer is only the fast path).
    """

    __tablename__ = "chat_stream_events"

    run_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("chat_stream_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    seq: Mapped[int] = mapped_column(Integer, nullable=False)
    event: Mapped[str] = mapped_column(String(64), nullable=False)
    data: Mapped[str] = mapped_column(Text, nullable=False)

    run: Mapped["ChatStreamRun"] = relationship("ChatStreamRun")

    __table_args__ = (
        UniqueConstraint("run_id", "seq", name="uq_chat_stream_events_run_seq"),
        Index("ix_chat_stream_events_run_seq", "run_id", "seq"),
    )
