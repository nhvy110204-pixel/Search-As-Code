import uuid
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from app.models.user_memory import UserMemory
from app.repositories.base import BaseRepository
from app.schemas.dto.memory import UserMemoryCreateDTO, UserMemoryUpdateDTO
from app.shared.enums import MemoryLayer


class UserMemoryRepository(BaseRepository[UserMemory, UserMemoryCreateDTO, UserMemoryUpdateDTO]):
    def __init__(self, db: Session):
        super().__init__(UserMemory, db)

    def get_owned(self, memory_id: uuid.UUID, user_id: uuid.UUID) -> Optional[UserMemory]:
        """Ownership-safe fetch: row only when it belongs to ``user_id``."""
        stmt = select(UserMemory).where(
            UserMemory.id == memory_id,
            UserMemory.user_id == user_id,
        )
        return self.db.execute(stmt).scalars().first()

    def get_by_embedding_id(self, embedding_id: uuid.UUID) -> Optional[UserMemory]:
        return self.db.execute(
            select(UserMemory).where(UserMemory.embedding_id == embedding_id)
        ).scalars().first()

    def find_active_by_hash(
        self, user_id: uuid.UUID, project_id: uuid.UUID | None, content_hash: str
    ) -> Optional[UserMemory]:
        stmt = select(UserMemory).where(
            UserMemory.user_id == user_id,
            UserMemory.content_hash == content_hash,
            UserMemory.is_active.is_(True),
        )
        if project_id is None:
            stmt = stmt.where(UserMemory.project_id.is_(None))
        else:
            stmt = stmt.where(UserMemory.project_id == project_id)
        return self.db.execute(stmt).scalars().first()

    def list_for_user(
        self,
        user_id: uuid.UUID,
        *,
        project_id: uuid.UUID | None = None,
        layer: MemoryLayer | None = None,
        is_active: bool | None = True,
        skip: int = 0,
        limit: int = 100,
    ) -> list[UserMemory]:
        stmt = select(UserMemory).where(UserMemory.user_id == user_id)
        if project_id is not None:
            stmt = stmt.where(UserMemory.project_id == project_id)
        if layer is not None:
            stmt = stmt.where(UserMemory.memory_layer == layer)
        if is_active is not None:
            stmt = stmt.where(UserMemory.is_active.is_(is_active))
        stmt = stmt.order_by(UserMemory.created_at.desc()).offset(skip).limit(limit)
        return list(self.db.execute(stmt).scalars().all())

    def count_for_user(
        self,
        user_id: uuid.UUID,
        *,
        project_id: uuid.UUID | None = None,
        layer: MemoryLayer | None = None,
        is_active: bool | None = True,
    ) -> int:
        stmt = select(func.count(UserMemory.id)).where(UserMemory.user_id == user_id)
        if project_id is not None:
            stmt = stmt.where(UserMemory.project_id == project_id)
        if layer is not None:
            stmt = stmt.where(UserMemory.memory_layer == layer)
        if is_active is not None:
            stmt = stmt.where(UserMemory.is_active.is_(is_active))
        return int(self.db.scalar(stmt) or 0)

    def touch_accessed(self, memory_ids: list[uuid.UUID]) -> None:
        if not memory_ids:
            return
        self.db.execute(
            update(UserMemory)
            .where(UserMemory.id.in_(memory_ids))
            .values(last_accessed_at=datetime.now(timezone.utc))
        )
        self.db.flush()

    def deactivate_owned(self, memory_id: uuid.UUID, user_id: uuid.UUID) -> bool:
        """Soft-delete (consolidator audit trail): set is_active=false, keep row."""
        result = self.db.execute(
            update(UserMemory)
            .where(
                UserMemory.id == memory_id,
                UserMemory.user_id == user_id,
                UserMemory.is_active.is_(True),
            )
            .values(is_active=False)
        )
        self.db.flush()
        return (result.rowcount or 0) > 0

    def hard_delete_owned(self, memory_id: uuid.UUID, user_id: uuid.UUID) -> bool:
        result = self.db.execute(
            UserMemory.__table__.delete().where(
                UserMemory.id == memory_id, UserMemory.user_id == user_id
            )
        )
        self.db.flush()
        return (result.rowcount or 0) > 0
