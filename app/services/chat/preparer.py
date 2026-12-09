from typing import Any
from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session
import uuid

from app.config.settings import settings
from app.core.unit_of_work import UnitOfWork
from app.models.chat_message import ChatMessage
from app.schemas.dto.chat import PreparedChatStream
from app.schemas.dto.chat_message import ChatMessageCreate
from app.schemas.dto.source import EvidenceRecord
from app.services.chat.constants import SYSTEM_PROMPT
from app.shared.enums import MessageRole, MessageStatus


class ChatStreamPreparer:

    def __init__(self, db: Session):
        self.db = db

    def prepare_messages(
        self,
        session_id: uuid.UUID,
        parent_id: uuid.UUID | None,
        content: str,
        user_id: uuid.UUID,
    ) -> tuple[ChatMessage, ChatMessage]:
        with UnitOfWork(self.db) as uow:
            chat_session = uow.chat_sessions.get(session_id)
            if not chat_session:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="Chat session not found"
                )
            if chat_session.user_id != user_id:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Chat session does not belong to user"
                )

            if parent_id:
                parent = uow.chat_messages.get(parent_id)
                if not parent or parent.session_id != session_id:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail="Parent message is invalid"
                    )

            user_message = uow.chat_messages.create(
                ChatMessageCreate(
                    session_id=session_id,
                    parent_id=parent_id,
                    role=MessageRole.USER,
                    content=content,
                )
            )
            uow.chat_messages.update(user_message, {"status": MessageStatus.COMPLETED})

            assistant_message = uow.chat_messages.create(
                ChatMessageCreate(
                    session_id=session_id,
                    parent_id=user_message.id,
                    role=MessageRole.ASSISTANT,
                    content="",
                )
            )
            uow.chat_messages.update(assistant_message, {"status": MessageStatus.STREAMING})

            # Phase 0.5: the Redis history invalidation is a blocking round
            # trip. It is executed by the caller (``prepare_stream``) in a
            # worker thread so the event loop is not stalled.

            return user_message, assistant_message

    def prepare_messages_for_cache_hit(
        self,
        session_id: uuid.UUID,
        parent_id: uuid.UUID | None,
        content: str,
        user_id: uuid.UUID,
        cached_content: str,
        citation_evidence: list[dict[str, Any]] | None = None,
    ) -> tuple[ChatMessage, ChatMessage]:
        """
        Chuẩn bị và lưu trực tiếp tin nhắn User và Assistant vào database ở trạng thái COMPLETED
        khi trúng Semantic Cache (Bypass qua OpenAI).
        """
        with UnitOfWork(self.db) as uow:
            chat_session = uow.chat_sessions.get(session_id)
            if not chat_session:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="Không tìm thấy phiên chat"
                )
            if chat_session.user_id != user_id:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Phiên chat không thuộc về người dùng hiện tại"
                )

            if parent_id:
                parent = uow.chat_messages.get(parent_id)
                if not parent or parent.session_id != session_id:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail="Tin nhắn cha không hợp lệ"
                    )

            # Tạo tin nhắn của User dạng COMPLETED
            user_message = uow.chat_messages.create(
                ChatMessageCreate(
                    session_id=session_id,
                    parent_id=parent_id,
                    role=MessageRole.USER,
                    content=content,
                )
            )
            uow.chat_messages.update(user_message, {"status": MessageStatus.COMPLETED})

            # Tạo tin nhắn phản hồi của Assistant dạng COMPLETED chứa dữ liệu cache
            assistant_message = uow.chat_messages.create(
                ChatMessageCreate(
                    session_id=session_id,
                    parent_id=user_message.id,
                    role=MessageRole.ASSISTANT,
                    content=cached_content,
                )
            )
            uow.chat_messages.update(assistant_message, {"status": MessageStatus.COMPLETED})
            if citation_evidence:
                valid_evidence = []
                for item in citation_evidence:
                    try:
                        valid_evidence.append(EvidenceRecord.model_validate(item).model_dump(mode="json"))
                    except (TypeError, ValueError):
                        continue
                if valid_evidence:
                    metadata = dict(assistant_message.metadata_) if isinstance(assistant_message.metadata_, dict) else {}
                    metadata["citation_evidence"] = valid_evidence
                    uow.chat_messages.update(assistant_message, {"metadata_": metadata})

            # Xóa cache lịch sử cũ để cập nhật lịch sử chat mới
            # Phase 0.5: the Redis invalidation is executed by the caller
            # (``prepare_stream``) in a worker thread.

            return user_message, assistant_message

    def build_provider_messages(
        self,
        session_id: uuid.UUID,
        current_message: str,
        parent_id: uuid.UUID | None = None,
    ) -> list[dict[str, str]]:
        provider_messages, _ = self.build_conversation_context(
            session_id,
            current_message,
            parent_id,
        )
        return provider_messages

    def build_conversation_context(
        self,
        session_id: uuid.UUID,
        current_message: str,
        parent_id: uuid.UUID | None,
    ) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
        history = self._load_branch_history(session_id, parent_id)
        messages = [{"role": MessageRole.SYSTEM.value, "content": SYSTEM_PROMPT}]
        budget_used = len(SYSTEM_PROMPT) + len(current_message)
        selected_history: list[ChatMessage] = []

        for message in reversed(history):
            if message.role not in {MessageRole.USER, MessageRole.ASSISTANT}:
                continue
            next_size = len(message.content or "")
            if budget_used + next_size > settings.CHAT_HISTORY_MAX_CHARS:
                break
            budget_used += next_size
            selected_history.append(message)

        for message in reversed(selected_history):
            messages.append({"role": message.role.value, "content": message.content})
        messages.append({"role": MessageRole.USER.value, "content": current_message})
        history_context = [
            {
                "role": message.role.value,
                "content": message.content or "",
                "citations": self._validated_citation_metadata(message),
            }
            for message in reversed(selected_history)
        ]
        return messages, history_context

    def _load_branch_history(
        self,
        session_id: uuid.UUID,
        parent_id: uuid.UUID | None,
    ) -> list[ChatMessage]:
        if parent_id is None:
            return []

        messages: list[ChatMessage] = []
        visited: set[uuid.UUID] = set()
        cursor_id = parent_id
        while cursor_id is not None and len(visited) < settings.CHAT_HISTORY_LIMIT:
            if cursor_id in visited:
                break
            visited.add(cursor_id)
            stmt = select(ChatMessage).where(
                ChatMessage.id == cursor_id,
                ChatMessage.session_id == session_id,
                ChatMessage.is_deleted.is_(False),
            )
            message = self.db.execute(stmt).scalar_one_or_none()
            if message is None:
                break
            if message.status == MessageStatus.COMPLETED:
                messages.append(message)
            cursor_id = message.parent_id
        messages.reverse()
        return messages

    @staticmethod
    def _validated_citation_metadata(message: ChatMessage) -> list[dict[str, Any]]:
        if message.role != MessageRole.ASSISTANT:
            return []
        metadata = message.metadata_ if isinstance(message.metadata_, dict) else {}
        raw_records = metadata.get("citation_evidence", [])
        if not isinstance(raw_records, list):
            return []
        records: list[dict[str, Any]] = []
        for raw_record in raw_records:
            try:
                record = EvidenceRecord.model_validate(raw_record)
            except (TypeError, ValueError):
                continue
            records.append(record.model_dump(mode="json"))
        return records
