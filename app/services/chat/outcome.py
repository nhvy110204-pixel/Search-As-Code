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
        extra_metadata: dict[str, Any] | None = None,
        session_events: list[dict[str, Any]] | None = None,
    ) -> None:
        message_values: dict[str, Any] = {
            "content": content,
            "status": MessageStatus.COMPLETED,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        }
        if extra_metadata:
            # FREE_LOOP tool history (docs/normal-free-loop-pattern.md §3):
            # sanitized records the next turn's projector rebuilds pairs
            # from. Merged into message metadata_ in _update_outcome.
            message_values["extra_metadata"] = dict(extra_metadata)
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
            session_events=session_events,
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
        extra_metadata: dict[str, Any] | None = None,
        session_events: list[dict[str, Any]] | None = None,
    ) -> None:
        # extra_metadata mirrors mark_completed: a FAILED assistant can
        # still carry the chat turn's tool_records/tool_order so the next
        # turn's interrupted anchor can project them (default None keeps
        # every existing caller byte-identical).
        message_values: dict[str, Any] = {
            "content": content,
            "status": MessageStatus.FAILED,
        }
        if extra_metadata:
            message_values["extra_metadata"] = dict(extra_metadata)
        self._update_outcome(
            prepared,
            message_values=message_values,
            run_values={
                "status": ChatStreamStatus.FAILED,
                "error_code": error_code,
                "error_message": error_message[:500],
                "completed_at": datetime.now(timezone.utc),
                "duration_ms": self._elapsed_ms(started_at),
                "time_to_first_delta_ms": self._elapsed_ms(started_at, first_delta_at) if first_delta_at else 0,
            },
            session_events=session_events,
        )

    def mark_disconnected(
        self,
        prepared: "PreparedChatStream",
        content: str,
        started_at: float,
        first_delta_at: float | None,
        extra_metadata: dict[str, Any] | None = None,
        session_events: list[dict[str, Any]] | None = None,
    ) -> None:
        message_values: dict[str, Any] = {
            "content": content,
            "status": MessageStatus.FAILED,
        }
        if extra_metadata:
            message_values["extra_metadata"] = dict(extra_metadata)
        self._update_outcome(
            prepared,
            message_values=message_values,
            run_values={
                "status": ChatStreamStatus.DISCONNECTED,
                "error_code": "disconnected",
                "error_message": "Client ngắt kết nối trước khi luồng hoàn tất",
                "completed_at": datetime.now(timezone.utc),
                "duration_ms": self._elapsed_ms(started_at),
                "time_to_first_delta_ms": self._elapsed_ms(started_at, first_delta_at) if first_delta_at else 0,
            },
            session_events=session_events,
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
        extra_metadata: dict[str, Any] | None = None,
        session_events: list[dict[str, Any]] | None = None,
    ) -> None:
        message_values: dict[str, Any] = {
            "content": content,
            "status": MessageStatus.FAILED,
        }
        if extra_metadata:
            message_values["extra_metadata"] = dict(extra_metadata)
        self._update_outcome(
            prepared,
            message_values=message_values,
            run_values={
                "status": ChatStreamStatus.DISCONNECTED,
                "error_code": "cancelled",
                "error_message": "Stream cancelled by user",
                "completed_at": datetime.now(timezone.utc),
                "duration_ms": self._elapsed_ms(started_at),
                "time_to_first_delta_ms": 0,
            },
            session_events=session_events,
        )

    def _update_outcome(
        self,
        prepared: "PreparedChatStream",
        message_values: dict,
        run_values: dict,
        session_events: list[dict[str, Any]] | None = None,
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
                    extra_metadata = updates.pop("extra_metadata", None)
                    if citation_evidence is not None or extra_metadata:
                        metadata = (
                            dict(message.metadata_)
                            if isinstance(message.metadata_, dict)
                            else {}
                        )
                        if citation_evidence is not None:
                            metadata["citation_evidence"] = citation_evidence
                        if extra_metadata:
                            metadata.update(extra_metadata)
                        updates["metadata_"] = metadata
                    uow.chat_messages.update(message, updates)

                _task_meta = None
                _task_execution_mode: Any = None
                if run:
                    _task_ctx: dict = {}
                    _task_repo_meta = getattr(uow, "sac_tasks", None)
                    if _task_repo_meta:
                        _task_meta = _task_repo_meta.get(
                            prepared.sac_task_id or prepared.run_id
                        )
                        if _task_meta is not None and isinstance(_task_meta.context, dict):
                            _task_ctx = _task_meta.context
                            _task_execution_mode = _task_ctx.get("execution_mode")
                    _run_meta_existing = getattr(run, "metadata_", None)
                    _run_meta = (
                        dict(_run_meta_existing)
                        if isinstance(_run_meta_existing, dict)
                        else {}
                    )
                    _run_meta["outcome_class"] = _outcome_class(
                        run_values, message_values, _task_ctx
                    )
                    run_values = {**run_values, "metadata_": _run_meta}
                    run_repository.update(run, run_values)

                task_repository = getattr(uow, "sac_tasks", None)
                # Reuse the task already read for the run-outcome context
                # above; only fetch here when that path did not run.
                task = _task_meta
                if task is None and task_repository:
                    task = task_repository.get(prepared.sac_task_id or prepared.run_id)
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

                # Session event log v1 (shadow): append-only, fail-safe.
                # ``session_events=None`` is the legacy path (no log write,
                # byte-identical behaviour); an explicit list — even empty —
                # opts this settle into the log. The append runs in a
                # savepoint inside this same transaction, so a log failure
                # can never roll back the message/run/task outcome above.
                if session_events is not None:
                    self._append_session_events_fail_safe(
                        db,
                        prepared=prepared,
                        message_values=message_values,
                        run_values=run_values,
                        middle_events=session_events,
                        uow=uow,
                        execution_mode=_task_execution_mode,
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

    # -- session event log v1 (shadow) -------------------------------------
    def _append_session_events_fail_safe(
        self,
        db: Any,
        *,
        prepared: "PreparedChatStream",
        message_values: dict,
        run_values: dict,
        middle_events: list[dict[str, Any]],
        uow: Any,
        execution_mode: Any = None,
    ) -> None:
        """Append this turn's events; never fail the settled chat turn.

        The append runs inside a SAVEPOINT of the outcome transaction
        (``db.begin_nested()``): if building or writing the log fails, only
        the savepoint rolls back and the message/run/task outcome committed
        by the surrounding UnitOfWork is untouched. (Sessions without
        ``begin_nested`` — test doubles only — fall back to a direct append
        whose failure is likewise logged and swallowed here.)
        """
        try:
            from sqlalchemy import select
            from sqlalchemy.orm import Session
            from app.models.session_event import SessionEvent
            from app.services.chat.session_events import (
                missing_session_events, settle_open_tool_calls,
            )

            existing = []
            if isinstance(db, Session):
                with db.begin_nested():
                    existing = list(db.execute(
                        select(SessionEvent).where(
                            SessionEvent.run_id == prepared.run_id,
                            SessionEvent.schema_version == 2,
                        ).order_by(SessionEvent.seq)
                    ).scalars().all())
            if existing:
                persisted = [
                    {"event_type": row.event_type, "payload": row.payload}
                    for row in existing
                ]
                middle_events = [
                    *middle_events, *settle_open_tool_calls([*persisted, *middle_events])
                ]
            events = self._build_turn_session_events(
                prepared,
                message_values=message_values,
                run_values=run_values,
                middle_events=middle_events,
                uow=uow,
                execution_mode=execution_mode,
            )
            if existing:
                events = [
                    {**event, "schema_version": 2}
                    for event in missing_session_events(existing, events)
                ]
        except Exception as exc:
            logger.warning(
                "Skipping session event log (build failed) run_id=%s "
                "session_id=%s error_type=%s",
                getattr(prepared, "run_id", None),
                getattr(prepared, "session_id", None),
                type(exc).__name__,
            )
            return
        if not events:
            return
        try:
            from app.observability.metrics import SESSION_EVENT_WRITES_TOTAL
            from app.services.chat.session_events import append_session_events

            begin_nested = getattr(db, "begin_nested", None)
            if callable(begin_nested):
                with begin_nested():
                    append_session_events(
                        db,
                        session_id=prepared.session_id,
                        run_id=prepared.run_id,
                        events=events,
                    )
            else:
                append_session_events(
                    db,
                    session_id=prepared.session_id,
                    run_id=prepared.run_id,
                    events=events,
                )
            SESSION_EVENT_WRITES_TOTAL.labels(path="settle", result="success").inc()
        except Exception as exc:
            try:
                from app.observability.metrics import SESSION_EVENT_WRITES_TOTAL

                SESSION_EVENT_WRITES_TOTAL.labels(path="settle", result="failure").inc()
            except Exception:
                pass
            logger.warning(
                "Failed to append session events run_id=%s session_id=%s "
                "error_type=%s (chat outcome unaffected)",
                getattr(prepared, "run_id", None),
                getattr(prepared, "session_id", None),
                type(exc).__name__,
            )

    def _build_turn_session_events(
        self,
        prepared: "PreparedChatStream",
        *,
        message_values: dict,
        run_values: dict,
        middle_events: list[dict[str, Any]],
        uow: Any,
        execution_mode: Any = None,
    ) -> list[dict[str, Any]]:
        """Head (turn.started/message.user/scope) + runner middle + tail.

        User content comes from the already-persisted user message row on
        this same UnitOfWork session when available, else from the last
        prepared provider message. When neither cleanly yields content,
        ``turn.started``/``message.user`` are skipped rather than invented.
        ``scope.decision`` is written only for a scope-blocked turn (the
        prepared DTO carries no finer scope detail — see §6 limits).
        """
        events: list[dict[str, Any]] = []
        user_message_id = getattr(prepared, "user_message_id", None)
        assistant_message_id = getattr(prepared, "assistant_message_id", None)

        user_content: Any = None
        user_row = None
        user_parent_id: Any = getattr(prepared, "parent_message_id", None)
        if user_message_id is not None:
            try:
                user_row = uow.chat_messages.get(user_message_id)
            except Exception:
                user_row = None
            if user_row is not None:
                user_content = getattr(user_row, "content", None)
                # Phase B branch anchoring: the persisted row is the
                # source of truth for the conversation chain.
                user_parent_id = getattr(user_row, "parent_id", user_parent_id)
        assistant_parent_id: Any = user_message_id
        if assistant_message_id is not None:
            try:
                _assistant_row = uow.chat_messages.get(assistant_message_id)
            except Exception:
                _assistant_row = None
            if _assistant_row is not None:
                assistant_parent_id = getattr(
                    _assistant_row, "parent_id", assistant_parent_id
                )
        if user_content is None:
            messages = getattr(prepared, "messages", None) or []
            if messages:
                last = messages[-1]
                if isinstance(last, dict):
                    user_content = last.get("content")
                else:
                    user_content = getattr(last, "content", None)
        if user_content is not None and user_message_id is not None:
            events.append(
                {
                    "event_type": "turn.started",
                    "payload": {
                        "user_message_id": str(user_message_id),
                        "assistant_message_id": (
                            str(assistant_message_id)
                            if assistant_message_id is not None
                            else None
                        ),
                    },
                }
            )
            events.append(
                {
                    "event_type": "message.user",
                    "payload": {
                        "message_id": str(user_message_id),
                        "parent_message_id": (
                            str(user_parent_id) if user_parent_id else None
                        ),
                        "content": str(user_content),
                    },
                }
            )

        # Exactly one checkpoint event per compacting turn, on every path
        # (grounded and Thường, trigger/manual/overflow alike): prepared
        # carries the payload whenever prepare-time compaction produced a
        # block. Legacy payloads without ``reason`` are normalised to
        # ``trigger``; overflow-recovery checkpoints arrive via the middle
        # events (runner session_events) instead and keep their reason.
        _checkpoint = getattr(prepared, "history_checkpoint", None)
        if isinstance(_checkpoint, dict) and _checkpoint:
            _checkpoint_payload = dict(_checkpoint)
            if not _checkpoint_payload.get("reason"):
                _checkpoint_payload["reason"] = "trigger"
            if not _checkpoint_payload.get("content"):
                _checkpoint_payload["content"] = _checkpoint_payload.get("summary") or ""
            if not _checkpoint_payload.get("summary"):
                _checkpoint_payload["summary"] = _checkpoint_payload.get("content") or ""
            events.append(
                {"event_type": "history.checkpoint", "payload": _checkpoint_payload}
            )

        if getattr(prepared, "scope_decision", None):
            events.append({"event_type": "scope.decision", "payload": prepared.scope_decision})
        elif getattr(prepared, "followup_mode", None) == "scope_blocked":
            events.append(
                {
                    "event_type": "scope.decision",
                    "payload": {
                        "policy": getattr(prepared, "chat_mode_policy", None),
                        "scope": "out",
                        "blocked": True,
                        "reason": getattr(prepared, "scope_block_reason", None),
                    },
                }
            )

        middle = [e for e in (middle_events or []) if isinstance(e, dict)]
        events.extend(middle)

        extra_metadata = message_values.get("extra_metadata")
        tool_records = (
            extra_metadata.get("tool_records")
            if isinstance(extra_metadata, dict)
            else None
        )
        if tool_records and not any(
            e.get("event_type") == "tool.call" for e in middle
        ):
            # Non-runner settle paths (tool records persisted without the
            # runner's own chronological tool events): synthesise the
            # call/result pairs from the sanitised records at the tail.
            for record in tool_records:
                if not isinstance(record, dict):
                    continue
                events.append(
                    {
                        "event_type": "tool.call",
                        "payload": {
                            "call_id": record.get("call_id"),
                            "name": record.get("name"),
                            "args": record.get("args") or {},
                        },
                    }
                )
                events.append(
                    {
                        "event_type": "tool.result",
                        "payload": {
                            "call_id": record.get("call_id"),
                            "name": record.get("name"),
                            "status": record.get("status"),
                            "result_summary": record.get("result_summary"),
                        },
                    }
                )

        # Close any tool call that never got its result (cancelled /
        # disconnected / failed mid-execution on a non-realtime settle):
        # settlement semantics already exist for the realtime path —
        # apply the same synthetic ABORTED_BEFORE_DISPATCH /
        # TOOL_OUTCOME_UNKNOWN results here so every logged call is
        # paired. No-op when all calls already have results (including
        # the realtime path, whose synthetics are already in ``middle``).
        try:
            from app.services.chat.session_events import settle_open_tool_calls

            events.extend(settle_open_tool_calls(events))
        except Exception:
            logger.debug("Open tool-call settlement skipped", exc_info=True)

        tool_records_count = (
            len(tool_records)
            if isinstance(tool_records, list) and tool_records
            else sum(
                1 for e in events if e.get("event_type") == "tool.result"
            )
        )
        assistant_payload: dict[str, Any] = {
            "message_id": (
                str(assistant_message_id)
                if assistant_message_id is not None
                else None
            ),
            "parent_message_id": (
                str(assistant_parent_id) if assistant_parent_id else None
            ),
            "tool_records_count": tool_records_count,
        }
        # Phase A coverage: every settle through this handler records the
        # settled assistant content (previously only realtime free-loop
        # turns carrying loop.model_request did), so the event projector
        # can rebuild assistant turns from any settle path — completed,
        # cancelled, failed, disconnected, scope-blocked, meta, fallback.
        # v1 payloads are sanitised at append time (8000-char strings);
        # v2 realtime payloads keep the full text. Citations mirror the
        # persisted evidence exactly as before.
        assistant_payload["content"] = message_values.get("content") or ""
        assistant_payload["citations"] = message_values.get("citation_evidence") or []
        if execution_mode:
            assistant_payload["execution_mode"] = str(execution_mode)
        events.append(
            {"event_type": "message.assistant", "payload": assistant_payload}
        )

        status_str = self._status_value(run_values.get("status"))
        if status_str == ChatStreamStatus.DISCONNECTED.value and (
            run_values.get("error_code") == "cancelled"
        ):
            status_str = "cancelled"
        finished_payload: dict[str, Any] = {"status": status_str}
        try:
            run = uow.chat_stream_runs.get(prepared.run_id)
            run_metadata = getattr(run, "metadata_", None)
            if isinstance(run_metadata, dict):
                for key in ("execution_mode", "fallback_reason"):
                    if run_metadata.get(key):
                        finished_payload[key] = run_metadata[key]
        except (AttributeError, KeyError):
            pass
        if "prompt_tokens" in message_values:
            finished_payload["prompt_tokens"] = message_values.get(
                "prompt_tokens"
            )
        if "completion_tokens" in message_values:
            finished_payload["completion_tokens"] = message_values.get(
                "completion_tokens"
            )
        if run_values.get("duration_ms") is not None:
            finished_payload["duration_ms"] = run_values.get("duration_ms")
        events.append(
            {"event_type": "turn.finished", "payload": finished_payload}
        )
        return events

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
