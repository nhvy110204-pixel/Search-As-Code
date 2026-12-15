from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, TYPE_CHECKING
from sqlalchemy import Boolean, DateTime, ForeignKey, Text, String, Index, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship
from .base import Base, AIEntityMixin
from app.shared.enums import MemoryLayer, MemoryType

if TYPE_CHECKING:
    from .project import Project
    from .user import User

# Postgres treats NULLs as distinct in unique indexes, so L3 rows (project_id
# NULL) need the COALESCE sentinel to dedupe on content_hash.
_ZERO_UUID = "00000000-0000-0000-0000-000000000000"


class UserMemory(AIEntityMixin, Base):
    """
    Semantic Long-term Memory: L2 (project-scoped) / L3 (global) rows.
    L1 recent-activity stamps live in ``MemoryEvent`` instead.
    Vector embedding được lưu trong Qdrant, Postgres chỉ lưu metadata + embedding_id reference.
    """
    __tablename__ = "user_memories"

    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    project_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), nullable=True, index=True,
        comment="NULL = L3 global, set = L2 project-scoped",
    )
    memory_layer: Mapped[MemoryLayer] = mapped_column(
        String(20), default=MemoryLayer.L3_GLOBAL, server_default=text("'l3_global'"), nullable=False,
    )
    memory_type: Mapped[MemoryType] = mapped_column(String(20), default=MemoryType.FACT, server_default=text("'fact'"), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False, comment="Nội dung văn bản được ghi nhớ")
    # Blake3 hex of normalized content; unique per (user, project, hash) among active rows.
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False, default="", server_default=text("''"), comment="Hash of normalized content for cheap dedup")
    is_active: Mapped[bool] = mapped_column(
        Boolean, default=True, server_default=text("true"), nullable=False,
        comment="False = superseded/soft-deleted by consolidator (audit trail kept)",
    )
    source_task_id: Mapped[uuid.UUID | None] = mapped_column(nullable=True, index=True, comment="SACTask/run that produced this memory")
    last_accessed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    # Qdrant embedding_id (UUID reference)
    embedding_id: Mapped[uuid.UUID] = mapped_column(nullable=False, index=True, comment="Reference to vector in Qdrant")

    user: Mapped["User"] = relationship("User")
    project: Mapped["Project | None"] = relationship("Project")

    __table_args__ = (
        Index(
            "uq_user_memories_user_project_hash_active",
            "user_id",
            text(f"COALESCE(project_id, '{_ZERO_UUID}'::uuid)"),
            "content_hash",
            unique=True,
            postgresql_where=text("is_active = true"),
        ),
        Index("idx_user_memories_user_layer", "user_id", "memory_layer"),
        Index("idx_user_memories_user_project_layer", "user_id", "project_id", "memory_layer"),
    )
