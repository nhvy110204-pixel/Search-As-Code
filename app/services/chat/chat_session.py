import uuid
from typing import Optional, Any, Dict

from fastapi import HTTPException

from app.models.chat_session import ChatSession
from app.repositories.chat_session import ChatSessionRepository
from app.schemas.dto.chat_session import ChatSessionCreate, ChatSessionUpdate, ChatSessionResponse, ChatSessionListResponse
from app.services.core.base import BaseService
from app.core.logger import service_boundary


class ChatSessionService(BaseService[ChatSession, ChatSessionCreate, ChatSessionUpdate]):
    def __init__(self, repository: ChatSessionRepository, uow=None):
        super().__init__(repository, uow)
        self.session_repo = repository

    @service_boundary("Check Project Access")
    def project_is_accessible(self, project_id: uuid.UUID, user_id: uuid.UUID) -> bool:
        """Chat session chỉ được tạo/truy cập trong project mà user sở hữu."""
        if self.uow is None:
            return False
        return self.uow.projects.check_read_permission(user_id, project_id)

    @service_boundary("Create Chat Session with User")
    def create_with_user(self, payload: ChatSessionCreate, user_id: uuid.UUID) -> ChatSession:
        """Create chat session with user_id directly."""
        create_data = payload.model_dump()
        create_data["user_id"] = user_id
        return self.repo.create(ChatSessionCreate(**create_data))

    @service_boundary("Get Chat Sessions Paginated")
    def get_sessions_paginated(
        self,
        page: int = 1,
        page_size: int = 100,
        filters: Optional[Dict[str, Any]] = None,
    ) -> ChatSessionListResponse:
        sessions, total = self.session_repo.list_chat_sessions(page=page, page_size=page_size, filters=filters)
        session_responses = [ChatSessionResponse.model_validate(s) for s in sessions]
        return ChatSessionListResponse(
            items=session_responses,
            total=total,
            page=page,
            page_size=page_size
        )

    @service_boundary("Get Chat Sessions by Project")
    def get_by_project(self, project_id: uuid.UUID, skip: int = 0, limit: int = 100) -> list[ChatSession]:
        return self.session_repo.get_by_project(project_id, skip=skip, limit=limit)

    @service_boundary("Update Chat Session")
    def update_owned(
        self, session_id: uuid.UUID, user_id: uuid.UUID, payload: ChatSessionUpdate
    ) -> ChatSession:
        """Cập nhật phiên: tiêu đề và khóa LLM cá nhân (BYOK) được dùng cho phiên."""
        session = self.repo.get(session_id)
        if not session or session.user_id != user_id:
            raise HTTPException(status_code=404, detail="Chat session not found")
        changes = payload.model_dump(exclude_unset=True)
        key_id = changes.get("llm_key_id")
        if key_id is not None:
            if self.uow is None:
                raise HTTPException(status_code=400, detail="LLM key not found")
            key = self.uow.user_llm_keys.get(key_id)
            if not key or key.user_id != user_id:
                raise HTTPException(status_code=400, detail="LLM key not found")
        if changes and set(changes) == {"llm_key_id"}:
            return self.session_repo.update_llm_key(session, changes.get("llm_key_id"))
        return self.repo.update(session, changes)
