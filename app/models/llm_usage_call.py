from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, Index, Integer, String, func, text
from sqlalchemy.orm import Mapped, mapped_column

from .base import Base, UUIDMixin


class LlmUsageCall(UUIDMixin, Base):
    """Durable per-call LLM usage ledger row (DeepTutor usage-ledger parity).

    One row per gateway-recorded LLM call (chat completions, streams,
    embeddings) aggregated from a run's ``TokenUsageCollector`` at run end.
    Only identifiers and numeric measurements are stored — never prompts,
    responses, credentials, or endpoint URLs.
    """

    __tablename__ = "llm_usage_calls"

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False, index=True
    )

    run_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("chat_stream_runs.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    session_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("chat_sessions.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    user_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=True, index=True
    )
    project_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("projects.id", ondelete="SET NULL"), nullable=True, index=True
    )

    node: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    provider: Mapped[str] = mapped_column(String(50), nullable=False, default="", server_default=text("''"))
    model: Mapped[str] = mapped_column(String(100), nullable=False, default="", server_default=text("''"))
    status: Mapped[str] = mapped_column(
        String(20), nullable=False, default="ok", server_default=text("'ok'")
    )
    input_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default=text("0"))
    output_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default=text("0"))
    cached_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default=text("0"))
    duration_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)

    __table_args__ = (
        Index("idx_llm_usage_calls_run_created", "run_id", "created_at"),
        Index("idx_llm_usage_calls_user_created", "user_id", "created_at"),
        Index("idx_llm_usage_calls_node_created", "node", "created_at"),
    )
