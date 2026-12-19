"""Xử lý kết quả cho luồng chat - cập nhật trạng thái run/message."""

import logging
import time
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from sqlalchemy.orm import Session, sessionmaker

from app.core.unit_of_work import UnitOfWork
from app.observability.metrics import (
    record_chat_stream_completed,
    record_chat_stream_disconnected,
    record_chat_stream_failed,
    record_sac_task_status,
)
from app.repositories.chat_stream_run import ChatStreamRunRepository
from app.shared.enums import ChatStreamStatus, MessageStatus, TaskStatus
from app.services.core.redis_service import redis_cache_service

if TYPE_CHECKING:
    from app.schemas.dto.chat import PreparedChatStream

logger = logging.getLogger(__name__)

_ABSTENTION_MARKERS = (
    "chưa nêu trong đoạn trích",
    "chưa đủ thông tin",
    "không có thông tin",
    "not specified in the retrieved evidence",
    "not enough information",
)


def _outcome_class(run_values: dict, message_values: dict, task_context: dict) -> str:
    """Internal answer-quality label stored on the run (never sent via SSE)."""
    status = run_values.get("status")
    status_value = status.value if hasattr(status, "value") else str(status)
    if status_value != "completed":
        return status_value
    content = str(message_values.get("content") or "").casefold()
    if any(marker in content for marker in _ABSTENTION_MARKERS):
        return "abstained"
    if str((task_context or {}).get("execution_mode") or "").endswith("fallback"):
        return "degraded"
    return "completed"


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
                # All outcome writes must share the UnitOfWork session. The
                # handler's legacy repo is bound to the request session, which
                # may already be closed by the time a background task settles.
                run_repository = uow.chat_stream_runs
                run = run_repository.get(prepared.run_id)
                if run is not None and self._status_value(run.status) in self._TERMINAL_RUN_STATUSES:
                    logger.info(
                        "Skipping outcome update for terminal run run_id=%s status=%s",
                        prepared.run_id,
                        self._status_value(run.status),
                    )
                    return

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

                if run:
                    _task_ctx: dict = {}
                    _task_repo_meta = getattr(uow, "sac_tasks", None)
                    if _task_repo_meta:
                        _task_meta = _task_repo_meta.get(
                            prepared.sac_task_id or prepared.run_id
                        )
                        if _task_meta is not None and isinstance(_task_meta.context, dict):
                            _task_ctx = _task_meta.context
                    _run_meta = (
                        dict(run.metadata_) if isinstance(run.metadata_, dict) else {}
                    )
                    _run_meta["outcome_class"] = _outcome_class(
                        run_values, message_values, _task_ctx
                    )
                    run_values = {**run_values, "metadata_": _run_meta}
                    run_repository.update(run, run_values)

                task_repository = getattr(uow, "sac_tasks", None)
                task = (
                    task_repository.get(prepared.sac_task_id or prepared.run_id)
                    if task_repository
                    else None
                )
                task_status: TaskStatus | None = None
                if task and self._status_value(task.status) not in self._TERMINAL_TASK_STATUSES:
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

            self._record_metrics(run_values, task_status)
            redis_cache_service.invalidate_history(prepared.session_id)
        finally:
            # Every terminal outcome must free the concurrent-stream slot.
            # Some exit paths (e.g. client disconnect) never reach the stream
            # generator's own cleanup, leaving a zombie Redis entry that
            # blocks the user until its deadline expires.
            try:
                r = redis_cache_service.redis
                if r is not None:
                    r.zrem(f"chat:active:{prepared.user_id}", str(prepared.run_id))
            except Exception as exc:
                logger.warning("Failed to release active stream slot from Redis: %s", exc)
            db.close()

    _TERMINAL_RUN_STATUSES = frozenset(
        {
            ChatStreamStatus.COMPLETED.value,
            ChatStreamStatus.FAILED.value,
            ChatStreamStatus.DISCONNECTED.value,
        }
    )
    _TERMINAL_TASK_STATUSES = frozenset(
        {
            TaskStatus.COMPLETED.value,
            TaskStatus.FAILED.value,
            TaskStatus.CANCELLED.value,
        }
    )

    @staticmethod
    def _status_value(value: Any) -> str:
        return value.value if hasattr(value, "value") else str(value)

    @staticmethod
    def _record_metrics(run_values: dict, task_status: TaskStatus | None) -> None:
        duration_seconds = max(int(run_values.get("duration_ms", 0) or 0), 0) / 1000
        status = run_values.get("status")
        status_value = status.value if hasattr(status, "value") else str(status)
        if status_value == ChatStreamStatus.COMPLETED.value:
            first_delta_ms = run_values.get("time_to_first_delta_ms") or None
            record_chat_stream_completed(
                duration_seconds,
                (first_delta_ms / 1000) if first_delta_ms else None,
            )
        elif status_value == ChatStreamStatus.FAILED.value:
            record_chat_stream_failed(duration_seconds)
        elif status_value == ChatStreamStatus.DISCONNECTED.value:
            record_chat_stream_disconnected(duration_seconds)
        if task_status is not None:
            record_sac_task_status(task_status.value)

    @staticmethod
    def _elapsed_ms(started_at: float, ended_at: float | None = None) -> int:
        return int(((ended_at if ended_at is not None else time.perf_counter()) - started_at) * 1000)
