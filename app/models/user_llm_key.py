from __future__ import annotations

import uuid
from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import JSON, Boolean, DateTime, ForeignKey, String, Text, Index, text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.base import AIEntityMixin, Base

if TYPE_CHECKING:
    from app.models.user import User


class UserLLMKey(AIEntityMixin, Base):
    __tablename__ = "user_llm_keys"

    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    provider: Mapped[str] = mapped_column(String(50), nullable=False)
    label: Mapped[str] = mapped_column(String(100), nullable=False)
    base_url: Mapped[str | None] = mapped_column(String(500), nullable=True)
    default_model: Mapped[str | None] = mapped_column(String(100), nullable=True)
    encrypted_api_key: Mapped[str] = mapped_column(Text, nullable=False)
    key_hint: Mapped[str] = mapped_column(String(32), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, server_default=text("true"), nullable=False)
    # Live model ids this credential can see, persisted at fetch time so the
    # picker survives reloads/devices without re-probing the provider.
    discovered_models: Mapped[list] = mapped_column(JSON, default=list, nullable=False, server_default=text("'[]'"))
    discovered_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    user: Mapped["User"] = relationship("User", back_populates="llm_keys")

    __table_args__ = (
        Index("idx_user_llm_keys_owner_provider", "user_id", "provider"),
    )
