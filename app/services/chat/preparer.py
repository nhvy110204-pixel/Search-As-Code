from typing import Any
from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session
import logging
import re
import uuid

from app.config.settings import settings
from app.core.unit_of_work import UnitOfWork
from app.core.utils import count_tokens
from app.models.chat_message import ChatMessage
from app.schemas.dto.chat import PreparedChatStream
from app.schemas.dto.chat_message import ChatMessageCreate
from app.schemas.dto.source import EvidenceRecord
from app.services.chat.constants import SYSTEM_PROMPT
from app.services.agent.memory_stamps import sanitize_stamp_label
from app.shared.enums import MemorySurface, MessageRole, MessageStatus

logger = logging.getLogger(__name__)

_CITATION_MARKER_RE = re.compile(r"\[(\d+)\]")


class ContextCompactor:
    """Deterministic (extractive) cross-run history compaction.

    Deviation from the plan's LLM-summary sketch, deliberately: this runs
    synchronously inside ``build_conversation_context`` on the request hot
    path, so it must not call an LLM. Older messages are compressed to
    their first lines with any citation markers preserved, and the full
    validated ``citation_evidence`` metadata stays attached in
    ``history_context`` so the finalizer can still revalidate follow-ups
    that rewrite a previous answer. Recent messages stay verbatim.
    """

    MAX_COMPACTED_CHARS = 8000
    EXCERPT_LINE_CHARS = 240
    EXCERPT_MAX_LINES = 2

    @classmethod
    def compact_message(cls, message: ChatMessage) -> str:
        content = message.content or ""
        lines = [line.strip() for line in content.splitlines() if line.strip()]
        excerpt_lines = [
            line[: cls.EXCERPT_LINE_CHARS]
            for line in lines[: cls.EXCERPT_MAX_LINES]
        ]
        excerpt = " ".join(excerpt_lines)
        markers = sorted(
            {int(m) for m in _CITATION_MARKER_RE.findall(content)}
        )
        if markers:
            marker_text = ", ".join(f"[{m}]" for m in markers)
            excerpt = f"{excerpt} [citations preserved: {marker_text}]"
        role = message.role.value.upper() if message.role else "MESSAGE"
        return f"- {role}: {excerpt}"

    @classmethod
    def compact_block(cls, older: list[ChatMessage]) -> str:
        lines = [cls.compact_message(message) for message in older]
        block = (
            "[Compacted earlier conversation — extractive summary, oldest first; "
            "citation markers/metadata are preserved for revalidation.]\n"
            + "\n".join(lines)
        )
        if len(block) > cls.MAX_COMPACTED_CHARS:
            block = block[: cls.MAX_COMPACTED_CHARS]
        return block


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
            self._record_chat_stamp(uow, chat_session, user_id, content)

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

    def _record_chat_stamp(self, uow, chat_session, user_id, content: str) -> None:
        """L1 ``chat`` stamp in the same transaction (savepoint-isolated so a
        stamp failure can never poison the message writes)."""
        try:
            with self.db.begin_nested():
                uow.memory_events.create_stamp(
                    user_id,
                    MemorySurface.CHAT,
                    sanitize_stamp_label(content, limit=120),
                    project_id=getattr(chat_session, "project_id", None),
                )
        except Exception:
            logger.warning("Failed to record L1 chat stamp", exc_info=True)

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
            self._record_chat_stamp(uow, chat_session, user_id, content)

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
        usable = [
            message
            for message in history
            if message.role in {MessageRole.USER, MessageRole.ASSISTANT}
        ]
        total_tokens = sum(count_tokens(message.content or "") for message in usable)
        if total_tokens > settings.HISTORY_SUMMARY_TRIGGER_TOKENS:
            try:
                return self._build_compacted_context(
                    usable, current_message, total_tokens
                )
            except Exception:
                # Fail-safe: compaction must never break the request; fall
                # back to the legacy drop-oldest selection below.
                logger.warning(
                    "History compaction failed; falling back to truncation",
                    exc_info=True,
                )
        return self._build_truncated_context(history, current_message)

    def _build_truncated_context(
        self,
        history: list[ChatMessage],
        current_message: str,
    ) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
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

    def _build_compacted_context(
        self,
        usable_history: list[ChatMessage],
        current_message: str,
        total_tokens: int,
    ) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
        reserve = min(
            ContextCompactor.MAX_COMPACTED_CHARS,
            max(1000, settings.CHAT_HISTORY_MAX_CHARS // 5),
        )
        budget = settings.CHAT_HISTORY_MAX_CHARS - reserve
        budget_used = len(SYSTEM_PROMPT) + len(current_message)
        selected: list[ChatMessage] = []
        for message in reversed(usable_history):
            next_size = len(message.content or "")
            if selected and budget_used + next_size > budget:
                break
            if budget_used + next_size > budget:
                break
            budget_used += next_size
            selected.append(message)
        selected.reverse()
        selected_ids = {message.id for message in selected}
        older = [m for m in usable_history if m.id not in selected_ids]
        compacted_block = ContextCompactor.compact_block(older) if older else ""

        try:
            from app.observability.metrics import MEMORY_COMPACTION_TOKENS_SAVED

            MEMORY_COMPACTION_TOKENS_SAVED.inc(
                max(
                    0,
                    total_tokens
                    - count_tokens(compacted_block)
                    - sum(count_tokens(m.content or "") for m in selected),
                )
            )
        except Exception:
            logger.debug("Failed to record compaction metric", exc_info=True)

        messages = [{"role": MessageRole.SYSTEM.value, "content": SYSTEM_PROMPT}]
        history_context: list[dict[str, Any]] = []
        if older:
            messages.append(
                {"role": MessageRole.SYSTEM.value, "content": compacted_block}
            )
            for message in older:
                history_context.append(
                    {
                        "role": message.role.value,
                        "content": ContextCompactor.compact_message(message),
                        "citations": self._validated_citation_metadata(message),
                    }
                )
        for message in selected:
            messages.append({"role": message.role.value, "content": message.content})
            history_context.append(
                {
                    "role": message.role.value,
                    "content": message.content or "",
                    "citations": self._validated_citation_metadata(message),
                }
            )
        messages.append({"role": MessageRole.USER.value, "content": current_message})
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
