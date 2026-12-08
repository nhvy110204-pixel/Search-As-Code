import uuid
from typing import Any, Dict, Optional

from fastapi import HTTPException

from app.config.plans import get_plan
from app.models.project import Project
from app.repositories.project import ProjectRepository
from app.schemas.dto.project import ProjectCreate, ProjectUpdate, ProjectResponse, ProjectListResponse
from app.services.core.base import BaseService
from app.core.logger import service_boundary
from app.core.audit import log_audit_event    


class ProjectService(BaseService[Project, ProjectCreate, ProjectUpdate]):
    def __init__(self, repository: ProjectRepository, uow=None):
        super().__init__(repository, uow)
        self.project_repo = repository

    @service_boundary("Create Project")
    def create(
        self,
        obj_in: ProjectCreate,
        ip_address: Optional[str] = None,
        user_agent: Optional[str] = None
    ) -> Project:
        """Create project and write audit log."""
        plan = get_plan(self._resolve_plan(obj_in.owner_user_id))
        if not plan.unlimited_projects:
            owned_projects = self.project_repo.count_owned_projects(obj_in.owner_user_id)
            if owned_projects >= plan.max_projects:
                raise HTTPException(
                    status_code=429,
                    detail=(
                        f"Project quota exceeded. You already have {owned_projects} projects, "
                        f"limit: {plan.max_projects}"
                    ),
                )
        project = super().create(obj_in)
        if project and self.uow:
            log_audit_event(
                uow=self.uow,
                user_id=obj_in.owner_user_id,
                project_id=project.id,
                action="project.create",
                status="success",
                context={"name": project.name},
                ip_address=ip_address,
                user_agent=user_agent
            )
        return project

    def _resolve_plan(self, user_id: uuid.UUID):
        """Lấy gói tài khoản của chủ sở hữu dự án; thiếu user thì dùng gói mặc định."""
        if not self.uow:
            return get_plan(None)
        user = self.uow.users.get(user_id)
        return get_plan(user.plan if user else None)

    @service_boundary("Get Project With Stats")
    def get_with_stats(self, id: uuid.UUID) -> Optional[ProjectResponse]:
        data = self.project_repo.get_project_with_stats(id=id)
        if not data:
            return None
        return ProjectResponse.model_validate(data)

    @service_boundary("Delete Project")
    def delete(
        self,
        id: uuid.UUID,
        user_id: Optional[uuid.UUID] = None,
        ip_address: Optional[str] = None,
        user_agent: Optional[str] = None,
        hard: bool = False
    ) -> bool:
        """Delete project and write audit log."""
        project = self.get(id)
        if not project:
            return False
        owner_user_id = project.owner_user_id
        # Audit log phải ghi TRƯỚC khi xoá: hard delete xoá hẳn row projects
        # còn audit_logs.project_id có FK tới projects, nên ghi sau sẽ vi phạm
        # FK và làm rollback cả việc xoá project.
        if self.uow:
            log_audit_event(
                uow=self.uow,
                user_id=user_id or owner_user_id,
                project_id=id,
                action="project.delete",
                status="success",
                context={"name": project.name, "hard_delete": hard},
                ip_address=ip_address,
                user_agent=user_agent
            )
        return super().delete(id, hard=hard)

    @service_boundary("Get Projects Paginated")
    def get_projects_paginated(
        self,
        page: int = 1,
        page_size: int = 100,
        filters: Optional[Dict[str, Any]] = None,
    ) -> ProjectListResponse:
        projects, total = self.project_repo.list_projects(page=page, page_size=page_size, filters=filters)
        project_responses = [ProjectResponse.model_validate(p) for p in projects]
        return ProjectListResponse(
            items=project_responses,
            total=total,
            page=page,
            page_size=page_size
        )