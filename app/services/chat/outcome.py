"""Xử lý kết quả cho luồng chat - cập nhật trạng thái run/message."""

import logging
import time
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from sqlalchemy.orm import Session, sessionmaker

from app.core.unit_of_work import UnitOfWork
from app.repositories.chat_stream_run import ChatStreamRunRepository
from app.shared.enums import ChatStreamStatus, MessageStatus, TaskStatus
from app.services.core.redis_service import redis_cache_service

if TYPE_CHECKING:
    from app.schemas.dto.chat import PreparedChatStream

logger = logging.getLogger(__name__)


class ChatStreamOutcomeHandler:

    def __init__(
        self,
        session_factory: sessionmaker[Session],
        stream_run_repo: ChatStreamRunRepository,
    ):
        self.session_factory = session_factory
        self.stream_run_repo = stream_run_repo

    def mark_completed(
        self,
        prepared: "PreparedChatStream",
        content: str,
        prompt_tokens: int,
        completion_tokens: int,
        started_at: float,
        first_delta_at: float | None,
        citation_evidence: list[Any] | None = None,
    ) -> None:
        message_values: dict[str, Any] = {
            "content": content,
            "status": MessageStatus.COMPLETED,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        }
        if citation_evidence is not None:
            serialized_evidence = []
            for record in citation_evidence:
                try:
                    serialized_evidence.append(
                        record.model_dump(mode="json")
                        if hasattr(record, "model_dump")
                        else record
                    )
                except (TypeError, ValueError):
                    logger.warning("Skipping malformed validated citation metadata")
            message_values["citation_evidence"] = serialized_evidence
        self._update_outcome(
            prepared,
            message_values=message_values,
            run_values={
                "status": ChatStreamStatus.COMPLETED,
                "completed_at": datetime.now(timezone.utc),
                "duration_ms": self._elapsed_ms(started_at),
                "time_to_first_delta_ms": self._elapsed_ms(started_at, first_delta_at) if first_delta_at else 0,
                "error_code": None,
                "error_message": None,
            },
        )
        logger.info(
            "luồng chat hoàn tất run_id=%s session_id=%s user_id=%s duration_ms=%s",
            prepared.run_id,
            prepared.session_id,
            prepared.user_id,
            self._elapsed_ms(started_at),
        )

    def mark_failed(
        self,
        prepared: "PreparedChatStream",
        content: str,
        error_code: str,
        error_message: str,
        started_at: float,
        first_delta_at: float | None,
    ) -> None:
        self._update_outcome(
            prepared,
            message_values={"content": content, "status": MessageStatus.FAILED},
            run_values={
                "status": ChatStreamStatus.FAILED,
                "error_code": error_code,
                "error_message": error_message[:500],
                "completed_at": datetime.now(timezone.utc),
                "duration_ms": self._elapsed_ms(started_at),
                "time_to_first_delta_ms": self._elapsed_ms(started_at, first_delta_at) if first_delta_at else 0,
            },
        )

    def mark_disconnected(
        self,
        prepared: "PreparedChatStream",
        content: str,
        started_at: float,
        first_delta_at: float | None,
    ) -> None:
        self._update_outcome(
            prepared,
            message_values={"content": content, "status": MessageStatus.FAILED},
            run_values={
                "status": ChatStreamStatus.DISCONNECTED,
                "error_code": "disconnected",
                "error_message": "Client ngắt kết nối trước khi luồng hoàn tất",
                "completed_at": datetime.now(timezone.utc),
                "duration_ms": self._elapsed_ms(started_at),
                "time_to_first_delta_ms": self._elapsed_ms(started_at, first_delta_at) if first_delta_at else 0,
            },
        )
        logger.info(
            "luồng chat bị ngắt kết nối run_id=%s session_id=%s user_id=%s duration_ms=%s",
            prepared.run_id,
            prepared.session_id,
            prepared.user_id,
            self._elapsed_ms(started_at),
        )

    def mark_cancelled(
        self,
        prepared: "PreparedChatStream",
        content: str,
        started_at: float,
    ) -> None:
        self._update_outcome(
            prepared,
            message_values={"content": content, "status": MessageStatus.FAILED},
            run_values={
                "status": ChatStreamStatus.DISCONNECTED,
                "error_code": "cancelled",
                "error_message": "Stream cancelled by user",
                "completed_at": datetime.now(timezone.utc),
                "duration_ms": self._elapsed_ms(started_at),
                "time_to_first_delta_ms": 0,
            },
        )

    def _update_outcome(
        self,
        prepared: "PreparedChatStream",
        message_values: dict,
        run_values: dict,
    ) -> None:
        db = self.session_factory()
        try:
            with UnitOfWork(db) as uow:
                message = uow.chat_messages.get(prepared.assistant_message_id)
                if message:
                    updates = dict(message_values)
                    citation_evidence = updates.pop("citation_evidence", None)
                    if citation_evidence is not None:
                        metadata = (
                            dict(message.metadata_)
                            if isinstance(message.metadata_, dict)
                            else {}
                        )
                        metadata["citation_evidence"] = citation_evidence
                        updates["metadata_"] = metadata
                    uow.chat_messages.update(message, updates)
                run = self.stream_run_repo.get(prepared.run_id)
                if run:
                    self.stream_run_repo.update(run, run_values)
                task_repository = getattr(uow, "sac_tasks", None)
                task = task_repository.get(prepared.run_id) if task_repository else None
                if task:
                    task_status = {
                        ChatStreamStatus.COMPLETED: TaskStatus.COMPLETED,
                        ChatStreamStatus.FAILED: TaskStatus.FAILED,
                        ChatStreamStatus.DISCONNECTED: TaskStatus.CANCELLED,
                    }.get(run_values.get("status"))
                    if task_status is not None:
                        task_context = task.context if isinstance(task.context, dict) else {}
                        if task_context.get("budget_exceeded"):
                            task_status = TaskStatus.FAILED
                        task_repository.update(
                            task,
                            {
                                "status": task_status,
                                "completed_at": run_values.get("completed_at", datetime.now(timezone.utc)),
                                "total_duration_ms": run_values.get("duration_ms", 0),
                            },
                        )
                if run_values.get("status") == ChatStreamStatus.DISCONNECTED:
                    from app.core.audit import log_audit_event
                    log_audit_event(
                        uow=uow,
                        user_id=prepared.user_id,
                        project_id=prepared.project_id,
                        action="chat.cancel",
                        status="success",
                        context={
                            "session_id": str(prepared.session_id),
                            "run_id": str(prepared.run_id),
                            "duration_ms": run_values.get("duration_ms", 0)
                        }
                    )

            redis_cache_service.invalidate_history(prepared.session_id)
        finally:
            db.close()

    @staticmethod
    def _elapsed_ms(started_at: float, ended_at: float | None = None) -> int:
        return int(((ended_at if ended_at is not None else time.perf_counter()) - started_at) * 1000)
