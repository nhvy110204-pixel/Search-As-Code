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
        if self.uow is None:
            return False
        return self.uow.projects.check_read_permission(user_id, project_id)

    @service_boundary("Create Chat Session with User")
    def create_with_user(self, payload: ChatSessionCreate, user_id: uuid.UUID) -> ChatSession:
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
        plan_active = changes.pop("plan_active", None)
        if plan_active is not None:
            metadata = dict(session.metadata_ or {})
            plan = dict(metadata.get("plan") or {})
            previous_active = bool(plan.get("active"))
            plan["active"] = bool(plan_active)
            metadata["plan"] = plan
            changes["metadata_"] = metadata
            if bool(plan_active) != previous_active:
                from app.services.chat.session_events import append_session_events

                _doc = plan.get("doc") if isinstance(plan.get("doc"), dict) else {}
                append_session_events(
                    self.session_repo.db,
                    session_id=session.id,
                    run_id=None,
                    events=[{
                        "event_type": "plan.mode_changed",
                        "schema_version": 2,
                        "payload": {
                            "active": bool(plan_active),
                            "revision": _doc.get("revision"),
                            "title": _doc.get("title"),
                        },
                    }],
                )
        if changes and set(changes) == {"llm_key_id"}:
            return self.session_repo.update_llm_key(session, changes.get("llm_key_id"))
        return self.repo.update(session, changes)

    @service_boundary("Approve Session Plan")
    def approve_plan(self, session_id: uuid.UUID, user_id: uuid.UUID) -> ChatSession:
        session = self.repo.get(session_id)
        if not session or session.user_id != user_id:
            raise HTTPException(status_code=404, detail="Chat session not found")
        metadata = dict(session.metadata_ or {})
        plan = dict(metadata.get("plan") or {})
        doc = plan.get("doc")
        if not isinstance(doc, dict) or not doc.get("content"):
            raise HTTPException(status_code=404, detail="No plan document for this session")
        if doc.get("status") == "approved":
            raise HTTPException(status_code=409, detail="Plan already approved")
        plan["doc"] = {**doc, "status": "approved"}
        plan["active"] = False
        plan["pending_execution"] = True
        metadata["plan"] = plan
        from app.services.chat.session_events import append_session_events

        append_session_events(
            self.session_repo.db,
            session_id=session.id,
            run_id=None,
            events=[{
                "event_type": "plan.approved",
                "schema_version": 2,
                "payload": {
                    "revision": doc.get("revision"),
                    "title": doc.get("title"),
                    "filename": doc.get("filename"),
                    "goal": doc.get("goal"),
                    "run_id": doc.get("run_id"),
                },
            }],
        )
        return self.repo.update(session, {"metadata_": metadata})
