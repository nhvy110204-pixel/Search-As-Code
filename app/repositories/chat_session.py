import uuid
from typing import Any, Dict, Optional
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from app.models.chat_session import ChatSession
from app.repositories.base import BaseRepository
from app.schemas.dto.chat_session import ChatSessionCreate, ChatSessionUpdate


class ChatSessionRepository(BaseRepository[ChatSession, ChatSessionCreate, ChatSessionUpdate]):
    def __init__(self, db: Session):
        super().__init__(ChatSession, db)

    def get_chat_session(self, id: uuid.UUID) -> Optional[ChatSession]:
        return self.get(id=id)

    def get_for_owner(self, session_id: uuid.UUID, user_id: uuid.UUID) -> Optional[ChatSession]:
        stmt = select(ChatSession).where(
            ChatSession.id == session_id,
            ChatSession.user_id == user_id,
        )
        return self.db.execute(stmt).scalars().first()

    def list_chat_sessions(
        self,
        page: int = 1,
        page_size: int = 100,
        filters: Optional[Dict[str, Any]] = None,
    ) -> tuple[list[ChatSession], int]:
        """Paginate chat sessions. Returns (sessions, total)."""
        query = select(ChatSession).where(ChatSession.is_deleted == False)

        if filters:
            if "project_id" in filters and filters["project_id"] is not None:
                query = query.filter(ChatSession.project_id == filters["project_id"])
            if "user_id" in filters and filters["user_id"] is not None:
                query = query.filter(ChatSession.user_id == filters["user_id"])

        count_query = select(func.count()).select_from(query.subquery())
        total = self.db.execute(count_query).scalar() or 0

        query = query.order_by(ChatSession.created_at.desc())
        query = query.offset((page - 1) * page_size).limit(page_size)
        results = self.db.execute(query).scalars().all()

        return list(results), total

    def update_llm_key(self, session: ChatSession, llm_key_id: Optional[uuid.UUID]) -> ChatSession:
        """Change only the session's BYOK preference, preserving updated_at.

        Switching model/key is a preference, not conversation activity, so
        it must not re-order the session by recency. Naming updated_at
        explicitly in the UPDATE overrides the column's onupdate default.
        """
        stmt = (
            update(ChatSession)
            .where(ChatSession.id == session.id)
            .values(llm_key_id=llm_key_id, updated_at=session.updated_at)
        )
        self.db.execute(stmt)
        self.db.flush()
        self.db.refresh(session)
        return session

    def get_by_project(self, project_id: uuid.UUID, skip: int = 0, limit: int = 100) -> list[ChatSession]:
        """Lấy danh sách chat sessions theo project."""
        return self.get_multi(filters={"project_id": project_id}, skip=skip, limit=limit)
