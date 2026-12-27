from __future__ import annotations

import uuid
from datetime import datetime
from typing import Optional

from sqlalchemy import BigInteger, DateTime, ForeignKey, Integer, String, UniqueConstraint, func, text
from sqlalchemy.orm import Mapped, mapped_column

from .base import Base, UUIDMixin


class SessionEventArchive(UUIDMixin, Base):
    """Index row for one cold session-event archive (lifecycle tier 1).

    One row covers one contiguous ``seq`` range of a session that was
    exported to a gzip JSONL archive and verified by sha256 before its hot
    payloads were stubbed. Plain ``Base`` + ``UUIDMixin`` like
    ``SessionEvent`` (no soft-delete/audit metadata): archive rows are an
    immutable index; deleting a chat session cascades them away.
    """

    __tablename__ = "session_event_archives"

    session_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("chat_sessions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    archive_key: Mapped[str] = mapped_column(String(512), nullable=False, unique=True)
    storage_backend: Mapped[str] = mapped_column(String(32), nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    bytes: Mapped[int] = mapped_column(BigInteger, nullable=False)
    event_count: Mapped[int] = mapped_column(Integer, nullable=False)
    seq_from: Mapped[int] = mapped_column(BigInteger, nullable=False)
    seq_to: Mapped[int] = mapped_column(BigInteger, nullable=False)
    archived_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    status: Mapped[str] = mapped_column(
        String(32), default="complete", server_default=text("'complete'"), nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now()
    )

    __table_args__ = (
        UniqueConstraint(
            "session_id", "seq_from", "seq_to",
            name="uq_session_event_archives_session_seq_range",
        ),
    )
