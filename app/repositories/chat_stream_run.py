from datetime import datetime, timezone
from typing import Optional
from uuid import UUID

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from app.models.chat_stream_run import ChatStreamRun
from app.repositories.base import BaseRepository
from app.shared.enums import ChatStreamStatus


class ChatStreamRunRepository(BaseRepository[ChatStreamRun, None, None]):

    def __init__(self, db: Session):
        super().__init__(ChatStreamRun, db)

    def get_by_user_and_client_request_id(
        self,
        user_id: UUID,
        client_request_id: str,
    ) -> Optional[ChatStreamRun]:
        stmt = select(ChatStreamRun).where(
            ChatStreamRun.user_id == user_id,
            ChatStreamRun.client_request_id == client_request_id,
            ChatStreamRun.is_deleted == False,
        )
        return self.db.execute(stmt).scalars().first()

    def count_user_runs(
        self,
        user_id: UUID,
        created_after: Optional[datetime] = None,
        statuses: Optional[set[ChatStreamStatus]] = None,
    ) -> int:
        stmt = select(func.count()).select_from(ChatStreamRun).where(
            ChatStreamRun.user_id == user_id,
            ChatStreamRun.is_deleted == False,
        )
        if created_after is not None:
            stmt = stmt.where(ChatStreamRun.created_at >= created_after)
        if statuses:
            stmt = stmt.where(ChatStreamRun.status.in_([status.value for status in statuses]))
        return self.db.execute(stmt).scalar() or 0

    def get_with_messages(self, run_id: UUID) -> Optional[ChatStreamRun]:
        stmt = select(ChatStreamRun).where(
            ChatStreamRun.id == run_id,
            ChatStreamRun.is_deleted == False,
        )
        return self.db.execute(stmt).scalars().first()

    def touch(self, run_id: UUID) -> None:
        """Advance ``updated_at`` as the producer heartbeat/lease."""
        stmt = (
            update(ChatStreamRun)
            .where(ChatStreamRun.id == run_id, ChatStreamRun.is_deleted == False)
            .values(updated_at=datetime.now(timezone.utc))
        )
        self.db.execute(stmt)
        self.db.flush()

    def list_stale_streaming_runs(
        self, before: datetime, limit: int = 100
    ) -> list[ChatStreamRun]:
        """STARTED/STREAMING runs not updated since ``before`` (orphans
        left behind by a lost worker or a process restart)."""
        stmt = (
            select(ChatStreamRun)
            .where(
                ChatStreamRun.status.in_(
                    [ChatStreamStatus.STARTED.value, ChatStreamStatus.STREAMING.value]
                ),
                ChatStreamRun.updated_at < before,
                ChatStreamRun.is_deleted == False,
            )
            .order_by(ChatStreamRun.updated_at.asc())
            .limit(limit)
        )
        return list(self.db.execute(stmt).scalars().all())

    def get_for_owner(self, run_id: UUID, user_id: UUID) -> Optional[ChatStreamRun]:
        stmt = select(ChatStreamRun).where(
            ChatStreamRun.id == run_id,
            ChatStreamRun.user_id == user_id,
            ChatStreamRun.is_deleted.is_(False),
        )
        return self.db.execute(stmt).scalars().first()

    def get_latest_for_assistant_message(
        self, session_id: UUID, assistant_message_id: UUID
    ) -> Optional[ChatStreamRun]:
        stmt = (
            select(ChatStreamRun)
            .where(
                ChatStreamRun.session_id == session_id,
                ChatStreamRun.assistant_message_id == assistant_message_id,
            )
            .order_by(ChatStreamRun.created_at.desc())
            .limit(1)
        )
        return self.db.execute(stmt).scalars().first()
