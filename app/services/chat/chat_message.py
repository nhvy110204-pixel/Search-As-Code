import uuid
from typing import Optional, Any, Dict, List
from app.models.chat_message import ChatMessage
from app.repositories.chat_message import ChatMessageRepository
from app.schemas.dto.chat_message import ChatMessageCreate, ChatMessageUpdate, ChatMessageListResponse
from app.services.core.base import BaseService
from app.schemas.dto.chat_message import ChatMessageResponse
from app.core.logger import service_boundary
from app.shared.enums import MessageRole
from app.services.agent.runtime.sse_payloads import public_evidence_citations


def serialize_chat_message(message: ChatMessage) -> ChatMessageResponse:
    response = ChatMessageResponse.model_validate(message)
    metadata = message.metadata_ if isinstance(message.metadata_, dict) else {}
    records = metadata.get("citation_evidence")
    if message.role == MessageRole.ASSISTANT and isinstance(records, list):
        response = response.model_copy(update={"citations": public_evidence_citations(records)})
    return response


class ChatMessageService(BaseService[ChatMessage, ChatMessageCreate, ChatMessageUpdate]):
    def __init__(self, repository: ChatMessageRepository):
        super().__init__(repository)
        self.message_repo = repository

    @service_boundary("Get Chat Messages Paginated")
    def get_messages_paginated(
        self,
        page: int = 1,
        page_size: int = 100,
        filters: Optional[Dict[str, Any]] = None,
    ) -> ChatMessageListResponse:
        
        messages, total = self.message_repo.list_chat_messages(page=page, page_size=page_size, filters=filters)
        message_responses = [serialize_chat_message(m) for m in messages]
        return ChatMessageListResponse(
            items=message_responses,
            total=total,
            page=page,
            page_size=page_size
        )

    @service_boundary("Get Chat Messages by Session")
    def get_by_session(self, session_id: uuid.UUID, skip: int = 0, limit: int = 100) -> List[ChatMessage]:
        return self.message_repo.get_by_session(session_id, skip=skip, limit=limit)

    @service_boundary("Check Chat Session Ownership")
    def session_is_owned(self, session_id: uuid.UUID, user_id: uuid.UUID) -> bool:
        return self.message_repo.session_is_owned(session_id, user_id)

    @service_boundary("Validate Chat Message Parent")
    def parent_belongs_to_session(self, parent_id: uuid.UUID, session_id: uuid.UUID) -> bool:
        return self.message_repo.parent_belongs_to_session(parent_id, session_id)

    @service_boundary("Get Owned Chat Message")
    def get_owned(self, message_id: uuid.UUID, user_id: uuid.UUID) -> ChatMessage | None:
        return self.message_repo.get_owned(message_id, user_id)

    @service_boundary("List Owned Chat Messages")
    def get_owned_messages_paginated(
        self,
        *,
        user_id: uuid.UUID,
        page: int = 1,
        page_size: int = 100,
        filters: Optional[Dict[str, Any]] = None,
    ) -> ChatMessageListResponse:
        messages, total = self.message_repo.list_chat_messages(
            page=page,
            page_size=page_size,
            filters=filters,
            user_id=user_id,
        )
        return ChatMessageListResponse(
            items=[serialize_chat_message(message) for message in messages],
            total=total,
            page=page,
            page_size=page_size,
        )
