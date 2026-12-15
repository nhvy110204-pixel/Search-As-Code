from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

from sqlalchemy import ForeignKey, Index, String, text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .base import Base, TimestampMixin, UUIDMixin
from app.shared.enums import MemorySurface

if TYPE_CHECKING:
    from .project import Project
    from .user import User


class MemoryEvent(UUIDMixin, TimestampMixin, Base):
    """L1 recent-activity stamp: one cheap row per user action (chat /
    document-ready / preference change). No body text beyond a short
    sanitized ``label``; recall renders these with a Python-computed
    ``days_ago``. Rows are purged after the retention window by Celery beat.
    """
    __tablename__ = "memory_events"

    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    project_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), nullable=True, index=True,
        comment="NULL for global surfaces (preference); set for chat/document",
    )
    surface: Mapped[MemorySurface] = mapped_column(String(20), nullable=False)
    label: Mapped[str] = mapped_column(String(200), nullable=False, comment="Sanitized one-line label, <=200 chars")

    user: Mapped["User"] = relationship("User")
    project: Mapped["Project | None"] = relationship("Project")

    __table_args__ = (
        Index("ix_memory_events_user_created", "user_id", text("created_at DESC")),
    )
