from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.sac_task import SACTask
from app.repositories.base import BaseRepository


class SACTaskRepository(BaseRepository[SACTask, None, None]):
    def __init__(self, db: Session):
        super().__init__(SACTask, db)

    def get_for_owner(self, task_id: UUID, user_id: UUID) -> SACTask | None:
        return self.db.execute(
            select(SACTask).where(SACTask.id == task_id, SACTask.user_id == user_id)
        ).scalar_one_or_none()

    def get_for_update(self, task_id: UUID) -> SACTask | None:
        """Lấy task kèm row lock để cập nhật bộ đếm token/chi phí an toàn."""
        return self.db.execute(
            select(SACTask).where(SACTask.id == task_id).with_for_update()
        ).scalar_one_or_none()
