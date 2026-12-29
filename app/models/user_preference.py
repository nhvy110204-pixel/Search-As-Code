from __future__ import annotations

import uuid
from typing import Any, TYPE_CHECKING
from sqlalchemy import ForeignKey, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship
from .base import Base, AIEntityMixin

if TYPE_CHECKING:
    from .user import User

class UserPreference(AIEntityMixin, Base):
    __tablename__ = "user_preferences"

    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), 
        unique=True,
        nullable=False,
        index=True
    )

    preferences: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        default=dict,
        server_default=text("'{}'::jsonb"),
        nullable=False
    )

    user: Mapped["User"] = relationship("User")
