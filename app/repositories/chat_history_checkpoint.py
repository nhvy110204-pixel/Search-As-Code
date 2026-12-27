from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy.orm import Session

from app.models.chat_history_checkpoint import ChatHistoryCheckpoint
from app.repositories.base import BaseRepository


class ChatHistoryCheckpointRepository(
    BaseRepository[ChatHistoryCheckpoint, None, None]
):
    def __init__(self, db: Session):
        super().__init__(ChatHistoryCheckpoint, db)

    def get_for_session(self, session_id: uuid.UUID) -> ChatHistoryCheckpoint | None:
        return self.db.get(ChatHistoryCheckpoint, session_id)

    def save_checkpoint(
        self,
        session_id: uuid.UUID,
        values: dict[str, Any],
    ) -> ChatHistoryCheckpoint:
        row = self.get_for_session(session_id)
        if row is None:
            row = ChatHistoryCheckpoint(session_id=session_id, **values)
            self.db.add(row)
        else:
            for field, value in values.items():
                setattr(row, field, value)
        self.db.flush()
        return row
