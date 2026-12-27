from typing import Any
from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session
import asyncio
import logging
import re
import uuid

from datetime import datetime, timezone

from app.config.settings import settings
from app.core.database import SessionLocal
from app.core.llm.context_window import resolve_effective_context_window
from app.core.logger import service_boundary
from app.core.unit_of_work import UnitOfWork
from app.core.utils import count_tokens
from app.models.chat_history_checkpoint import ChatHistoryCheckpoint
from app.models.chat_message import ChatMessage
from app.models.chat_session import ChatSession
from app.models.user_llm_key import UserLLMKey
from app.schemas.dto.chat import PreparedChatStream
from app.schemas.dto.chat_message import ChatMessageCreate
from app.schemas.dto.source import EvidenceRecord
from app.services.chat.constants import SYSTEM_PROMPT
from app.services.agent.memory_stamps import sanitize_stamp_label
from app.shared.enums import MemorySurface, MessageRole, MessageStatus

logger = logging.getLogger(__name__)

_CITATION_MARKER_RE = re.compile(r"\[(\d+)\]")


class ContextCompactor:
    """Cross-run history compaction.

    The synchronous path is deterministic (extractive): older messages are
    compressed to their first lines with any citation markers preserved,
    and the full validated ``citation_evidence`` metadata stays attached
    in ``history_context`` so the finalizer can still revalidate
    follow-ups that rewrite a previous answer. Recent messages stay
    verbatim. The async path additionally tries an LLM structured
    checkpoint (see ``ChatStreamPreparer._llm_compacted_block``) and falls
    back to this extractive block on any failure.
    """

    HEADER_EXTRACTIVE = (
        "[Compacted earlier conversation — extractive summary, oldest first; "
        "citation markers/metadata are preserved for revalidation.]"
    )
    HEADER_LLM = "[LLM-compacted earlier conversation — structured checkpoint]"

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
    def max_compacted_chars(cls) -> int:
        try:
            value = int(getattr(settings, "HISTORY_COMPACTION_MAX_CHARS", 0) or 0)
        except (TypeError, ValueError):
            value = 0
        return value or cls.MAX_COMPACTED_CHARS

    @classmethod
    def compact_block(cls, older: list[ChatMessage]) -> str:
        lines = [cls.compact_message(message) for message in older]
        header = cls.HEADER_EXTRACTIVE + "\n"
        max_chars = cls.max_compacted_chars()
        # Keep the NEWEST compacted lines: drop oldest lines first instead
        # of truncating the tail (which kept the oldest messages and
        # discarded the newest compacted ones).
        while lines and len(header) + len("\n".join(lines)) > max_chars:
            lines.pop(0)
        block = header + "\n".join(lines)
        if len(block) > max_chars:
            keep = max_chars - len(header)
            block = header + (block[len(header):][-keep:] if keep > 0 else "")
        return block


class ChatStreamPreparer:

    def __init__(self, db: Session, checkpoint_session_factory=SessionLocal):
        self.db = db
        # Short-lived dedicated sessions for checkpoint IO only (phase 1):
        # never the request session, whose commit/rollback/thread are owned
        # by the caller/UnitOfWork. Injectable so tests can pass a fake.
        self.checkpoint_session_factory = checkpoint_session_factory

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
        *,
        include_interrupted_assistant_anchor: bool = False,
    ) -> list[dict[str, str]]:
        provider_messages, _ = self.build_conversation_context(
            session_id,
            current_message,
            parent_id,
            include_interrupted_assistant_anchor=include_interrupted_assistant_anchor,
        )
        return provider_messages

    def build_conversation_context(
        self,
        session_id: uuid.UUID,
        current_message: str,
        parent_id: uuid.UUID | None,
        *,
        include_interrupted_assistant_anchor: bool = False,
        force_compact: bool = False,
        compaction_reason: str = "trigger",
    ) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
        self.last_history_checkpoint = None
        history = self._load_branch_history(session_id, parent_id)
        anchor = self._maybe_load_anchor(
            session_id, parent_id, include_interrupted_assistant_anchor
        )
        usable = [
            message
            for message in history
            if message.role in {MessageRole.USER, MessageRole.ASSISTANT}
        ]
        total_tokens = sum(count_tokens(message.content or "") for message in usable)
        if force_compact or total_tokens > self._compaction_trigger_tokens(session_id):
            try:
                return self._build_compacted_context(
                    usable, current_message, total_tokens, anchor=anchor,
                    force_compact=force_compact, reason=compaction_reason,
                )
            except Exception:
                # Fail-safe: compaction must never break the request; fall
                # back to the legacy drop-oldest selection below.
                logger.warning(
                    "History compaction failed; falling back to truncation",
                    exc_info=True,
                )
        return self._build_truncated_context(history, current_message, anchor=anchor)

    @service_boundary("Build Chat Conversation Context")
    async def build_conversation_context_async(
        self,
        session_id: uuid.UUID,
        current_message: str,
        parent_id: uuid.UUID | None,
        *,
        llm_summarize: Any = None,
        include_interrupted_assistant_anchor: bool = False,
        record_history_checkpoint: bool = False,
        force_compact: bool = False,
        compaction_reason: str = "trigger",
    ) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
        """Async twin of ``build_conversation_context``.

        When the token trigger fires (or ``force_compact`` is set — manual
        ``/compact`` / overflow recovery) and an
        ``llm_summarize(system, human)`` awaitable is supplied, older
        history is compacted into an LLM structured checkpoint
        (DB-persisted, fold-in on later calls); any failure falls back to
        the deterministic extractive block. Without a summarizer (or under
        the trigger) behaviour is identical to the synchronous method.

        A compaction records ``self.last_history_checkpoint`` — the payload
        the outcome settle emits once as ``history.checkpoint`` — for every
        mode (grounded and Thường alike); ``compaction_reason`` tags it
        ``trigger`` (default) / ``manual_compact`` / ``overflow_recovery``.
        The attribute is reset on every build. ``record_history_checkpoint``
        is retained for call-site compatibility; checkpoint capture is on
        by default for all callers now.
        """
        self.last_history_checkpoint = None
        history = self._load_branch_history(session_id, parent_id)
        anchor = self._maybe_load_anchor(
            session_id, parent_id, include_interrupted_assistant_anchor
        )
        usable = [
            message
            for message in history
            if message.role in {MessageRole.USER, MessageRole.ASSISTANT}
        ]
        total_tokens = sum(count_tokens(message.content or "") for message in usable)
        if force_compact or total_tokens > self._compaction_trigger_tokens(session_id):
            try:
                if force_compact:
                    selected, older = self._select_forced_compaction_window(usable)
                else:
                    selected, older = self._select_compaction_window(usable, current_message)
                if not older:
                    if force_compact:
                        logger.info(
                            "nothing_to_compact session_id=%s reason=%s",
                            session_id, compaction_reason,
                        )
                    return self._build_truncated_context(
                        history, current_message, anchor=anchor
                    )
                block: str | None = None
                if llm_summarize is not None and older:
                    block = await self._llm_compacted_block(session_id, older, llm_summarize)
                from app.observability.metrics import HISTORY_COMPACTION_TOTAL

                if not block:
                    block = ContextCompactor.compact_block(older) if older else ""
                    HISTORY_COMPACTION_TOTAL.labels(
                        method="extractive",
                        result="fallback" if llm_summarize is not None else "success",
                    ).inc()
                else:
                    HISTORY_COMPACTION_TOTAL.labels(
                        method="llm", result="success"
                    ).inc()
                result = self._assemble_compacted_context(
                    selected, older, current_message, block, total_tokens,
                    anchor=anchor, reason=compaction_reason,
                )
                if not record_history_checkpoint:
                    self.last_history_checkpoint = None
                return result
            except Exception:
                from app.observability.metrics import HISTORY_COMPACTION_TOTAL

                HISTORY_COMPACTION_TOTAL.labels(
                    method="truncation", result="fallback"
                ).inc()
                logger.warning(
                    "History compaction failed; falling back to truncation",
                    exc_info=True,
                )
        return self._build_truncated_context(history, current_message, anchor=anchor)

    def _build_truncated_context(
        self,
        history: list[ChatMessage],
        current_message: str,
        anchor: Any = None,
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
        history_context = []
        for message in reversed(selected_history):
            entry: dict[str, Any] = {
                "role": message.role.value,
                "content": message.content or "",
                "message_id": str(message.id),
                "citations": self._validated_citation_metadata(message),
            }
            # FREE_LOOP projector input (docs/normal-free-loop-pattern.md):
            # only present when the stored turn ran tools/order, so
            # entries for ordinary turns stay byte-identical to before.
            self._with_tool_metadata(entry, message)
            history_context.append(entry)
        self._insert_anchor_entry(
            history_context,
            [message.id for message in reversed(selected_history)],
            anchor,
        )
        return messages, history_context

    def _build_compacted_context(
        self,
        usable_history: list[ChatMessage],
        current_message: str,
        total_tokens: int,
        anchor: Any = None,
        *,
        force_compact: bool = False,
        reason: str = "trigger",
    ) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
        if force_compact:
            selected, older = self._select_forced_compaction_window(usable_history)
            if not older:
                logger.info("nothing_to_compact reason=%s", reason)
                return self._build_truncated_context(
                    usable_history, current_message, anchor=anchor
                )
        else:
            selected, older = self._select_compaction_window(usable_history, current_message)
        compacted_block = ContextCompactor.compact_block(older) if older else ""
        return self._assemble_compacted_context(
            selected, older, current_message, compacted_block, total_tokens,
            anchor=anchor, reason=reason,
        )

    @staticmethod
    def _select_forced_compaction_window(
        usable_history: list[ChatMessage],
    ) -> tuple[list[ChatMessage], list[ChatMessage]]:
        """Forced split (manual ``/compact`` / overflow recovery).

        Unlike the trigger window (budget-sized verbatim tail), a forced
        compaction always keeps exactly the newest completed pair verbatim
        (or the single newest message when history does not end with a
        pair) and compacts everything older — ``older`` is empty only when
        history holds nothing beyond that newest pair, which is the
        ``nothing_to_compact`` case.
        """
        if not usable_history:
            return [], []
        if (
            len(usable_history) >= 2
            and usable_history[-1].role == MessageRole.ASSISTANT
            and usable_history[-2].role == MessageRole.USER
        ):
            return list(usable_history[-2:]), list(usable_history[:-2])
        return list(usable_history[-1:]), list(usable_history[:-1])

    def _select_compaction_window(
        self,
        usable_history: list[ChatMessage],
        current_message: str,
    ) -> tuple[list[ChatMessage], list[ChatMessage]]:
        """Split history into (recent verbatim window, older span).

        Guarantee: the single newest user+assistant pair is ALWAYS
        retained verbatim, even if it alone exceeds the budget. In the
        normal shape (history ends with an assistant answer) that pair is
        the newest assistant message plus the user message before it; the
        budget only gates messages older than that pair. A history ending
        in a user message has no completed newest pair, so only the
        newest message itself is forced.
        """
        reserve = min(
            ContextCompactor.MAX_COMPACTED_CHARS,
            max(1000, settings.CHAT_HISTORY_MAX_CHARS // 5),
        )
        budget = settings.CHAT_HISTORY_MAX_CHARS - reserve
        budget_used = len(SYSTEM_PROMPT) + len(current_message)
        selected: list[ChatMessage] = []
        for index, message in enumerate(reversed(usable_history)):
            next_size = len(message.content or "")
            if budget_used + next_size > budget:
                completes_newest_pair = (
                    index == 1
                    and len(selected) == 1
                    and selected[0].role == MessageRole.ASSISTANT
                    and message.role == MessageRole.USER
                )
                if index != 0 and not completes_newest_pair:
                    break
            budget_used += next_size
            selected.append(message)
        selected.reverse()
        selected_ids = {message.id for message in selected}
        older = [m for m in usable_history if m.id not in selected_ids]
        return selected, older

    def _assemble_compacted_context(
        self,
        selected: list[ChatMessage],
        older: list[ChatMessage],
        current_message: str,
        compacted_block: str,
        total_tokens: int = 0,
        anchor: Any = None,
        reason: str = "trigger",
    ) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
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
        if older and compacted_block:
            # Checkpoint capture for the settle-time ``history.checkpoint``
            # event (every mode reads it via ``last_history_checkpoint``);
            # covered span is exactly the older window the block replaced.
            covered_id = getattr(older[-1], "id", None)
            self.last_history_checkpoint = {
                "content": compacted_block,
                "summary": compacted_block,
                "covered_through_id": str(covered_id) if covered_id else None,
                "covered_count": len(older),
                "version": str(
                    getattr(settings, "HISTORY_COMPACTION_PROMPT_VERSION", "v1") or "v1"
                ),
                "reason": reason or "trigger",
            }
        if older:
            messages.append(
                {"role": MessageRole.SYSTEM.value, "content": compacted_block}
            )
            for message in older:
                entry = {
                    "role": message.role.value,
                    "content": ContextCompactor.compact_message(message),
                    "message_id": str(message.id),
                    "citations": self._validated_citation_metadata(message),
                }
                self._with_tool_metadata(entry, message)
                history_context.append(entry)
        for message in selected:
            messages.append({"role": message.role.value, "content": message.content})
            entry = {
                "role": message.role.value,
                "content": message.content or "",
                "message_id": str(message.id),
                "citations": self._validated_citation_metadata(message),
            }
            self._with_tool_metadata(entry, message)
            history_context.append(entry)
        self._insert_anchor_entry(
            history_context,
            [message.id for message in older] + [message.id for message in selected],
            anchor,
        )
        messages.append({"role": MessageRole.USER.value, "content": current_message})
        return messages, history_context

    # --- LLM structured compaction (async, DB-persisted, fail-safe) ---

    def _resolve_session_model_name(self, session_id: uuid.UUID) -> str:
        """Model whose window should size compaction for this session.

        The session's BYOK key default_model when bound, else the configured
        platform default. Any lookup failure falls back to the default.
        """
        try:
            db = getattr(self, "db", None)
            if db is not None:
                session = db.get(ChatSession, session_id)
                key_id = getattr(session, "llm_key_id", None) if session else None
                if key_id:
                    key = db.get(UserLLMKey, key_id)
                    model = getattr(key, "default_model", None)
                    if model:
                        return str(model)
        except Exception:
            logger.debug("Compaction model resolution failed; using configured default", exc_info=True)
        return str(getattr(settings, "CHAT_MODEL_NAME", "") or "")

    def _compaction_trigger_tokens(self, session_id: uuid.UUID) -> int:
        """Window-relative trigger (DeepTutor-style budget, legacy ceiling).

        derived = min(max(256, window * HISTORY_BUDGET_RATIO),
                      HISTORY_PLAN_MAX_TOKENS); effective trigger is that
        derived budget capped at the historic fixed threshold, so small
        windows compact earlier while today's model keeps today's trigger.
        """
        window = resolve_effective_context_window(
            model=self._resolve_session_model_name(session_id)
        )
        ratio = float(getattr(settings, "HISTORY_BUDGET_RATIO", 0.35) or 0.35)
        cap = int(getattr(settings, "HISTORY_PLAN_MAX_TOKENS", 14000) or 14000)
        derived = min(max(256, int(window * ratio)), cap)
        legacy = int(getattr(settings, "HISTORY_SUMMARY_TRIGGER_TOKENS", 12000) or 12000)
        return min(derived, legacy)

    def _checkpoint_session_factory(self):
        # ``__new__``-built instances (tests) may lack the attribute.
        return getattr(self, "checkpoint_session_factory", None) or SessionLocal

    @staticmethod
    def _checkpoint_table_enabled() -> bool:
        return bool(getattr(settings, "HISTORY_CHECKPOINT_TABLE_ENABLED", False))

    @staticmethod
    def _legacy_checkpoint_payload(db, session_id: uuid.UUID, version: str) -> dict[str, Any] | None:
        row = UnitOfWork(db).chat_sessions.get_chat_session(session_id)
        meta = getattr(row, "metadata_", None) if row else None
        payload = meta.get("history_compaction") if isinstance(meta, dict) else None
        if not isinstance(payload, dict):
            return None
        if str(payload.get("version") or "") != str(version):
            return None
        if not str(payload.get("summary") or "").strip():
            return None
        if not str(payload.get("covered_through_id") or ""):
            return None
        return payload

    @staticmethod
    def _table_checkpoint_payload(row, version: str) -> dict[str, Any] | None:
        if row is None:
            return None
        if str(getattr(row, "version", None) or "") != str(version):
            return None
        if not str(getattr(row, "summary", None) or "").strip():
            return None
        covered = getattr(row, "covered_through_id", None)
        if covered is None or not str(covered):
            return None
        try:
            covered_count = int(getattr(row, "covered_count", 0) or 0)
        except (TypeError, ValueError):
            covered_count = 0
        return {
            "summary": str(row.summary),
            "covered_through_id": str(covered),
            "covered_count": covered_count,
            "version": str(row.version),
        }

    @staticmethod
    def _apply_checkpoint_row(db, session_id: uuid.UUID, version: str, payload: dict[str, Any]) -> None:
        """Add-or-update the table row on ``db`` (no commit; caller owns it)."""
        raw_covered = payload.get("covered_through_id")
        if isinstance(raw_covered, uuid.UUID):
            covered_through_id = raw_covered
        else:
            covered_through_id = uuid.UUID(str(raw_covered))
        try:
            covered_count = int(payload.get("covered_count") or 0)
        except (TypeError, ValueError):
            covered_count = 0
        values = {
            "summary": str(payload.get("summary") or ""),
            "covered_through_id": covered_through_id,
            "covered_count": covered_count,
            "version": str(version),
        }
        UnitOfWork(db).chat_history_checkpoints.save_checkpoint(
            session_id, values
        )

    @classmethod
    def _write_checkpoint_to_table(
        cls, db, session_id: uuid.UUID, version: str, payload: dict[str, Any]
    ) -> None:
        """Upsert via get-then-add/update + commit on the given (own) session.

        On failure (e.g. concurrent add hitting the PK), roll back that
        session and retry once as get-then-update.
        """
        try:
            cls._apply_checkpoint_row(db, session_id, version, payload)
            db.commit()
        except Exception:
            try:
                db.rollback()
            except Exception:
                pass
            cls._apply_checkpoint_row(db, session_id, version, payload)
            db.commit()

    def _read_compaction_checkpoint(
        self, session_id: uuid.UUID, version: str
    ) -> dict[str, Any] | None:
        """Persisted checkpoint (call via ``asyncio.to_thread``).

        All DB access uses a short-lived dedicated session from
        ``checkpoint_session_factory`` — never ``self.db``.
        """
        try:
            with self._checkpoint_session_factory()() as db:
                try:
                    if self._checkpoint_table_enabled():
                        try:
                            table_row = UnitOfWork(
                                db
                            ).chat_history_checkpoints.get_for_session(session_id)
                        except Exception:
                            from app.observability.metrics import HISTORY_CHECKPOINT_IO_ERRORS_TOTAL

                            HISTORY_CHECKPOINT_IO_ERRORS_TOTAL.labels(
                                operation="read"
                            ).inc()
                            logger.debug(
                                "Checkpoint table read failed; falling back to legacy",
                                exc_info=True,
                            )
                            try:
                                db.rollback()
                            except Exception:
                                pass
                            table_row = None
                        payload = self._table_checkpoint_payload(table_row, version)
                        if payload is not None:
                            return payload
                        legacy = self._legacy_checkpoint_payload(db, session_id, version)
                        if legacy is None:
                            return None
                        # Migrate-on-read, best-effort on this same dedicated
                        # session: a failed write must not spoil the read.
                        try:
                            self._write_checkpoint_to_table(db, session_id, version, legacy)
                        except Exception:
                            from app.observability.metrics import HISTORY_CHECKPOINT_IO_ERRORS_TOTAL

                            HISTORY_CHECKPOINT_IO_ERRORS_TOTAL.labels(
                                operation="write"
                            ).inc()
                            logger.debug(
                                "Compaction checkpoint migrate-on-read failed",
                                exc_info=True,
                            )
                            try:
                                db.rollback()
                            except Exception:
                                pass
                        return legacy
                    return self._legacy_checkpoint_payload(db, session_id, version)
                except Exception:
                    from app.observability.metrics import HISTORY_CHECKPOINT_IO_ERRORS_TOTAL

                    HISTORY_CHECKPOINT_IO_ERRORS_TOTAL.labels(
                        operation="read"
                    ).inc()
                    logger.debug("Compaction checkpoint read failed", exc_info=True)
                    try:
                        db.rollback()
                    except Exception:
                        pass
                    return None
        except Exception:
            from app.observability.metrics import HISTORY_CHECKPOINT_IO_ERRORS_TOTAL

            HISTORY_CHECKPOINT_IO_ERRORS_TOTAL.labels(operation="read").inc()
            logger.debug("Compaction checkpoint read failed", exc_info=True)
            return None

    def _write_compaction_checkpoint(
        self,
        session_id: uuid.UUID,
        version: str,
        payload: dict[str, Any],
    ) -> None:
        """Persist the checkpoint (call via ``asyncio.to_thread``).

        Dedicated short-lived session only; commit/rollback never touch the
        request session (``self.db``).
        """
        try:
            with self._checkpoint_session_factory()() as db:
                try:
                    if self._checkpoint_table_enabled():
                        self._write_checkpoint_to_table(db, session_id, version, payload)
                        return
                    row = UnitOfWork(db).chat_sessions.get_chat_session(session_id)
                    if row is None:
                        return
                    meta = dict(row.metadata_) if isinstance(row.metadata_, dict) else {}
                    meta["history_compaction"] = {
                        **payload,
                        "version": str(version),
                        "updated_at": datetime.now(timezone.utc).isoformat(),
                    }
                    row.metadata_ = meta
                    db.commit()
                except Exception:
                    from app.observability.metrics import HISTORY_CHECKPOINT_IO_ERRORS_TOTAL

                    HISTORY_CHECKPOINT_IO_ERRORS_TOTAL.labels(
                        operation="write"
                    ).inc()
                    logger.debug("Compaction checkpoint write failed", exc_info=True)
                    try:
                        db.rollback()
                    except Exception:
                        pass
        except Exception:
            from app.observability.metrics import HISTORY_CHECKPOINT_IO_ERRORS_TOTAL

            HISTORY_CHECKPOINT_IO_ERRORS_TOTAL.labels(operation="write").inc()
            logger.debug("Compaction checkpoint write failed", exc_info=True)

    def _compaction_transcript(self, messages: list[ChatMessage]) -> str:
        lines: list[str] = []
        for message in messages:
            role = message.role.value.upper() if message.role else "MESSAGE"
            content = (message.content or "")[:2000]
            mapping = ""
            records = self._validated_citation_metadata(message)
            if records:
                parts = [
                    f"[{rec.get('evidence_index')}] document_id={rec.get('document_id')} "
                    f"page_number={rec.get('page_number')}"
                    for rec in records
                ]
                mapping = " (citation mapping: " + "; ".join(parts) + ")"
            lines.append(f"{role}: {content}{mapping}")
        return "\n\n".join(lines)

    async def _llm_compacted_block(
        self,
        session_id: uuid.UUID,
        older: list[ChatMessage],
        llm_summarize: Any,
    ) -> str | None:
        """Structured checkpoint for ``older`` via ``llm_summarize``.

        Persisted on the session row (covered-through id + prompt version);
        later calls fold in only the uncovered newer older-messages on
        top of the stored checkpoint. Returns ``None`` on any failure so
        the caller falls back to the extractive block.
        """
        try:
            if not getattr(settings, "HISTORY_COMPACTION_LLM_ENABLED", True):
                return None
            from app.services.agent.prompts import load_prompt

            version = str(getattr(settings, "HISTORY_COMPACTION_PROMPT_VERSION", "v1") or "v1")
            max_chars = ContextCompactor.max_compacted_chars()
            older_ids = [str(message.id) for message in older]
            cached = await asyncio.to_thread(
                self._read_compaction_checkpoint, session_id, version
            )
            previous_summary: str | None = None
            uncovered = older
            if cached is not None and str(cached.get("covered_through_id")) in older_ids:
                pos = older_ids.index(str(cached.get("covered_through_id")))
                previous_summary = str(cached.get("summary") or "")
                uncovered = older[pos + 1:]
                if not uncovered and previous_summary:
                    summary = previous_summary[:max_chars]
                    return ContextCompactor.HEADER_LLM + "\n" + summary
            if previous_summary:
                human = (
                    "Previous checkpoint:\n"
                    f"{previous_summary}\n\n"
                    "Newer messages to fold in:\n"
                    f"{self._compaction_transcript(uncovered)}"
                )
            else:
                human = self._compaction_transcript(uncovered)
            if not human.strip():
                return None
            summary = await llm_summarize(load_prompt("history_compaction_system.txt"), human)
            summary = str(summary or "").strip()
            if not summary:
                return None
            summary = summary[:max_chars]
            payload = {
                "summary": summary,
                "covered_through_id": older_ids[-1] if older_ids else "",
                "covered_count": len(older),
            }
            await asyncio.to_thread(
                self._write_compaction_checkpoint, session_id, version, payload
            )
            return ContextCompactor.HEADER_LLM + "\n" + summary
        except Exception:
            logger.warning("LLM history compaction failed; using extractive fallback", exc_info=True)
            return None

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

    # --- Interrupted-assistant anchor (mode Thường / chat only) ---
    #
    # Narrow seam (deliberately *beside* ``_load_branch_history``, which
    # stays COMPLETED-only for every existing caller): when the chat
    # stream opts in, a second newest-first walk finds the nearest
    # non-COMPLETED assistant (FAILED in DB terms — cancelled,
    # disconnected, timeout and budget settlements all land there) and
    # the builders splice ONE entry for it into ``history_context``
    # only. Provider ``messages``, token counting and compaction window
    # selection keep using the COMPLETED list untouched, so grounded
    # modes never see the anchor.

    def _maybe_load_anchor(
        self,
        session_id: uuid.UUID,
        parent_id: uuid.UUID | None,
        include: bool,
    ) -> Any | None:
        if not include:
            return None
        try:
            return self._load_interrupted_assistant_anchor(session_id, parent_id)
        except Exception:
            logger.debug(
                "Interrupted assistant anchor lookup failed; continuing without it",
                exc_info=True,
            )
            return None

    def _load_interrupted_assistant_anchor(
        self,
        session_id: uuid.UUID,
        parent_id: uuid.UUID | None,
    ) -> ChatMessage | None:
        """Nearest non-COMPLETED assistant in the branch, newest-first."""
        if parent_id is None:
            return None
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
            status = getattr(message.status, "value", message.status)
            if (
                message.role == MessageRole.ASSISTANT
                and str(status) != MessageStatus.COMPLETED.value
            ):
                return message
            cursor_id = message.parent_id
        return None

    def _interrupted_entry(self, message: ChatMessage) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "role": MessageRole.ASSISTANT.value,
            "content": message.content or "",
            "message_id": str(getattr(message, "id", "") or ""),
            "citations": self._validated_citation_metadata(message),
            "_interrupted": True,
        }
        self._with_tool_metadata(entry, message)
        return entry

    def _insert_anchor_entry(
        self,
        history_context: list[dict[str, Any]],
        message_ids: list[Any],
        anchor: Any | None,
    ) -> None:
        """Splice the anchor entry at its chronological position.

        The anchor's parent is its user message, so it belongs right
        after that message in the completed ordering; when the parent
        is not in the (possibly truncated) window, append at the end
        (the anchor is by construction the nearest interrupted turn).
        """
        if anchor is None:
            return
        anchor_id = getattr(anchor, "id", None)
        if anchor_id is not None and anchor_id in message_ids:
            return
        parent_id = getattr(anchor, "parent_id", None)
        if parent_id in message_ids:
            index = message_ids.index(parent_id) + 1
        else:
            index = len(history_context)
        history_context.insert(index, self._interrupted_entry(anchor))

    def _with_tool_metadata(
        self, entry: dict[str, Any], message: ChatMessage
    ) -> dict[str, Any]:
        """Attach FREE_LOOP ``tool_records``/``tool_order`` when stored."""
        tool_records = self._tool_records_metadata(message)
        if tool_records:
            entry["tool_records"] = tool_records
        tool_order = self._tool_order_metadata(message)
        if tool_order:
            entry["tool_order"] = tool_order
        return entry

    @staticmethod
    def _tool_records_metadata(message: ChatMessage) -> list[dict[str, Any]]:
        """FREE_LOOP tool history stored on the assistant message (§3).

        Records are the sanitized summaries written by the free loop at
        turn end (``metadata_["tool_records"]``); anything malformed is
        dropped so a corrupt row can never break history assembly.
        """
        if message.role != MessageRole.ASSISTANT:
            return []
        metadata = message.metadata_ if isinstance(message.metadata_, dict) else {}
        raw_records = metadata.get("tool_records", [])
        if not isinstance(raw_records, list):
            return []
        records: list[dict[str, Any]] = []
        for raw in raw_records:
            if not isinstance(raw, dict):
                continue
            call_id = str(raw.get("call_id") or "").strip()
            name = str(raw.get("name") or "").strip()
            if not call_id or not name:
                continue
            records.append(
                {
                    "call_id": call_id,
                    "name": name,
                    "args": raw.get("args") if isinstance(raw.get("args"), dict) else {},
                    # Mirrors the 4000-char storage cap
                    # (_TOOL_RECORD_RESULT_MAX_CHARS in loop.py).
                    "result_summary": str(raw.get("result_summary") or "")[:4000],
                    "status": str(raw.get("status") or "completed"),
                }
            )
        return records

    @staticmethod
    def _tool_order_metadata(message: ChatMessage) -> list[str]:
        """Frozen wire-name order stored on the assistant message.

        Mirrors ``_tool_records_metadata``: only present when the stored
        free-loop turn persisted ``metadata_["tool_order"]``; malformed
        values are dropped so a corrupt row can never break assembly or
        resurrect a tool the current policy excluded (the loop applies
        policy filtering before reordering by this list).
        """
        if message.role != MessageRole.ASSISTANT:
            return []
        metadata = message.metadata_ if isinstance(message.metadata_, dict) else {}
        raw = metadata.get("tool_order")
        if not isinstance(raw, list):
            return []
        order: list[str] = []
        seen: set[str] = set()
        for item in raw:
            if isinstance(item, str) and item.strip() and item.strip() not in seen:
                seen.add(item.strip())
                order.append(item.strip())
        return order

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
