from sqlalchemy.orm import Session

from app.models.task_artifact import TaskArtifact
from app.repositories.base import BaseRepository


class TaskArtifactRepository(BaseRepository[TaskArtifact, None, None]):
    def __init__(self, db: Session):
        super().__init__(TaskArtifact, db)
