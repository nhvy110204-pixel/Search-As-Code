import uuid
from datetime import datetime, timedelta, timezone
from typing import Optional

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.models.memory_event import MemoryEvent
from app.repositories.base import BaseRepository
from app.schemas.dto.memory import MemoryEventCreateDTO


class MemoryEventRepository(BaseRepository[MemoryEvent, MemoryEventCreateDTO, MemoryEventCreateDTO]):
    def __init__(self, db: Session):
        super().__init__(MemoryEvent, db)

    def create_stamp(
        self,
        user_id: uuid.UUID,
        surface,
        label: str,
        project_id: Optional[uuid.UUID] = None,
    ) -> MemoryEvent:
        return self.create(
            {
                "user_id": user_id,
                "project_id": project_id,
                "surface": surface,
                "label": label[:200],
            }
        )

    def recent_stamps(
        self,
        user_id: uuid.UUID,
        project_id: Optional[uuid.UUID],
        *,
        days: int = 7,
        limit: int = 20,
    ) -> list[MemoryEvent]:
        """Newest-first stamps in the window.

        Scope: rows for this project plus global rows (``project_id IS NULL``,
        e.g. preference stamps) so global activity stays visible from any
        project. With no project context only global rows are returned.
        """
        cutoff = datetime.now(timezone.utc) - timedelta(days=max(0, int(days)))
        stmt = select(MemoryEvent).where(
            MemoryEvent.user_id == user_id,
            MemoryEvent.created_at >= cutoff,
        )
        if project_id is None:
            stmt = stmt.where(MemoryEvent.project_id.is_(None))
        else:
            stmt = stmt.where(
                (MemoryEvent.project_id == project_id)
                | (MemoryEvent.project_id.is_(None))
            )
        stmt = stmt.order_by(MemoryEvent.created_at.desc()).limit(limit)
        return list(self.db.execute(stmt).scalars().all())

    def purge_older_than(self, cutoff: datetime) -> int:
        result = self.db.execute(
            delete(MemoryEvent).where(MemoryEvent.created_at < cutoff)
        )
        self.db.flush()
        return int(result.rowcount or 0)
