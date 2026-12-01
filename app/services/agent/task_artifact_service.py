from __future__ import annotations

import mimetypes
import os
import re
import shutil
import tempfile
import uuid
from pathlib import Path

from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config.settings import settings
from app.core.logger import service_boundary
from app.models.sac_task import SACTask
from app.models.task_artifact import TaskArtifact


class TaskArtifactService:
    @staticmethod
    @service_boundary("Persist Task Artifacts")
    def persist_outputs(
        db: Session,
        *, task_id: uuid.UUID,
        output_dir: Path,
        coverage_score: float | None = None,
        confidence_score: float | None = None,
    ) -> list[TaskArtifact]:
        task = db.get(SACTask, task_id)
        if task is None:
            return []
        root = Path(settings.ARTIFACT_STORAGE_ROOT).resolve()
        root.mkdir(parents=True, exist_ok=True)
        items: list[TaskArtifact] = []
        persisted_count = 0
        for source in output_dir.iterdir():
            if persisted_count >= settings.MAX_TASK_ARTIFACT_COUNT:
                break
            if source.is_symlink() or not source.is_file() or source.name.startswith("."):
                continue
            if (
                source.name in {"completion_signal.json", "final_results.json", "findings.json"}
                or source.name.startswith(("script_", "retrieval_turn_"))
                or source.name.endswith((".py", ".tmp"))
            ):
                continue
            size = source.stat().st_size
            if size > settings.MAX_TASK_ARTIFACT_BYTES:
                continue
            safe_name = re.sub(r"[^A-Za-z0-9._ ()-]", "_", source.name)
            safe_name = safe_name.strip(" .")[:180] or "output"
            artifact_id = uuid.uuid4()
            destination_dir = root / str(task.user_id) / str(task_id)
            destination_dir.mkdir(parents=True, exist_ok=True)
            destination = destination_dir / f"{artifact_id}_{safe_name}"
            fd, temporary_name = tempfile.mkstemp(prefix=f".{artifact_id}.", suffix=".tmp", dir=destination_dir)
            os.close(fd)
            try:
                shutil.copyfile(source, temporary_name)
                os.replace(temporary_name, destination)
            finally:
                try:
                    os.unlink(temporary_name)
                except FileNotFoundError:
                    pass
            relative_path = destination.relative_to(root).as_posix()
            item = TaskArtifact(
                id=artifact_id, task_id=task_id, file_name=safe_name,
                relative_path=relative_path, file_size_bytes=size,
                mime_type=mimetypes.guess_type(source.name)[0] or "application/octet-stream",
                coverage_score=coverage_score,
                confidence_score=confidence_score,
            )
            db.add(item)
            items.append(item)
            persisted_count += 1
        try:
            db.commit()
        except Exception:
            db.rollback()
            for item in items:
                try:
                    (root / item.relative_path).unlink(missing_ok=True)
                except OSError:
                    pass
            raise
        return items

    @staticmethod
    @service_boundary("Get Owned Task Artifact")
    def get_owned(db: Session, artifact_id: uuid.UUID, user_id: uuid.UUID) -> tuple[TaskArtifact, Path]:
        item = db.scalar(
            select(TaskArtifact)
            .join(SACTask, SACTask.id == TaskArtifact.task_id)
            .where(
                TaskArtifact.id == artifact_id,
                TaskArtifact.is_deleted.is_(False),
                SACTask.user_id == user_id,
            )
        )
        if item is None:
            raise HTTPException(status_code=404, detail="Artifact not found")
        root = Path(settings.ARTIFACT_STORAGE_ROOT).resolve()
        path = (root / item.relative_path).resolve()
        if root not in path.parents or path.is_symlink() or not path.is_file():
            raise HTTPException(status_code=404, detail="Artifact not found")
        return item, path
