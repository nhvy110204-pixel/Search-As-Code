import uuid

from fastapi import APIRouter, Depends
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.api.dependencies.auth import get_current_user
from app.core.database import get_db
from app.models.user import User
from app.services.agent.task_artifact_service import TaskArtifactService

router = APIRouter(prefix="/artifacts", tags=["Task Artifacts"])


@router.get("/{artifact_id}/download")
def download_artifact(
    artifact_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    item, path = TaskArtifactService.get_owned(db, artifact_id, current_user.id)
    return FileResponse(path, filename=item.file_name, media_type=item.mime_type)
