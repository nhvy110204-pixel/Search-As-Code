"""Phase 0 contract tests for ChatStreamOutcomeHandler.

The handler must:
* read and write ChatStreamRun / ChatMessage / SACTask through a single
  UnitOfWork session (never through the request-scoped repository), and
* never overwrite an already terminal run.
"""
from __future__ import annotations

import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from app.schemas.dto.chat import PreparedChatStream
from app.services.chat.outcome import ChatStreamOutcomeHandler
from app.shared.enums import ChatStreamStatus, MessageStatus, TaskStatus


class _RecordingRepository:
    """Minimal repository double that records every read/write."""

    def __init__(self, entity=None):
        self.entity = entity
        self.get_calls: list[uuid.UUID] = []
        self.update_calls: list[tuple[object, dict]] = []

    def get(self, entity_id):
        self.get_calls.append(entity_id)
        return self.entity

    def update(self, entity, values):
        self.update_calls.append((entity, values))
        for key, value in values.items():
            setattr(entity, key, value)
        return entity


def _prepared(run_id: uuid.UUID, *, assistant_message_id: uuid.UUID) -> PreparedChatStream:
    return PreparedChatStream(
        run_id=run_id,
        user_id=uuid.uuid4(),
        session_id=uuid.uuid4(),
        user_message_id=uuid.uuid4(),
        assistant_message_id=assistant_message_id,
        messages=[],
        sac_task_id=run_id,
        project_id=uuid.uuid4(),
    )


def _handler(monkeypatch, uow, *, session_factory=None):
    monkeypatch.setattr(
        "app.services.chat.outcome.UnitOfWork",
        lambda _db: uow,
    )
    monkeypatch.setattr(
        "app.services.chat.outcome.redis_cache_service.invalidate_history",
        lambda _session_id: None,
    )
    session = MagicMock()
    factory = session_factory or (lambda: session)
    handler = ChatStreamOutcomeHandler(
        session_factory=factory,
        # The legacy request-scoped repository must never be consulted.
        stream_run_repo=MagicMock(
            get=MagicMock(side_effect=AssertionError("stale repository used")),
            update=MagicMock(side_effect=AssertionError("stale repository used")),
        ),
    )
    return handler, session


def test_update_outcome_uses_fresh_uow_session_for_all_writes(monkeypatch):
    run_id = uuid.uuid4()
    assistant_message_id = uuid.uuid4()
    run = SimpleNamespace(id=run_id, status=ChatStreamStatus.STREAMING)
    message = SimpleNamespace(id=assistant_message_id, metadata_={})
    task = SimpleNamespace(id=run_id, status=TaskStatus.RUNNING, context={})

    runs = _RecordingRepository(run)
    messages = _RecordingRepository(message)
    tasks = _RecordingRepository(task)

    class Uow:
        chat_stream_runs = runs
        chat_messages = messages
        sac_tasks = tasks

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

    handler, session = _handler(monkeypatch, Uow())
    prepared = _prepared(run_id, assistant_message_id=assistant_message_id)

    handler.mark_completed(
        prepared,
        "Final answer [1]",
        10,
        5,
        started_at=1.0,
        first_delta_at=1.1,
    )

    # The run must be read and written through the UnitOfWork repository.
    assert runs.get_calls == [run_id]
    assert len(runs.update_calls) == 1
    _, run_values = runs.update_calls[0]
    assert run_values["status"] == ChatStreamStatus.COMPLETED

    # The message must be updated on the same session.
    assert messages.get_calls == [assistant_message_id]
    assert len(messages.update_calls) == 1
    _, message_values = messages.update_calls[0]
    assert message_values["status"] == MessageStatus.COMPLETED

    # The SaC task must be updated on the same session.
    assert tasks.get_calls == [run_id]
    assert len(tasks.update_calls) == 1
    _, task_values = tasks.update_calls[0]
    assert task_values["status"] == TaskStatus.COMPLETED

    session.close.assert_called_once()


def test_update_outcome_does_not_overwrite_a_terminal_run(monkeypatch):
    run_id = uuid.uuid4()
    assistant_message_id = uuid.uuid4()
    run = SimpleNamespace(id=run_id, status=ChatStreamStatus.COMPLETED)
    message = SimpleNamespace(id=assistant_message_id, metadata_={})

    runs = _RecordingRepository(run)
    messages = _RecordingRepository(message)

    class Uow:
        chat_stream_runs = runs
        chat_messages = messages
        sac_tasks = None

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

    handler, _session = _handler(monkeypatch, Uow())
    prepared = _prepared(run_id, assistant_message_id=assistant_message_id)

    handler.mark_disconnected(prepared, "partial", 1.0, 1.1)

    assert runs.update_calls == []
    assert messages.update_calls == []


def test_update_outcome_records_disconnect_metrics_for_cancelled_run(monkeypatch):
    run_id = uuid.uuid4()
    assistant_message_id = uuid.uuid4()
    run = SimpleNamespace(id=run_id, status=ChatStreamStatus.STREAMING)
    message = SimpleNamespace(id=assistant_message_id, metadata_={})
    task = SimpleNamespace(id=run_id, status=TaskStatus.RUNNING, context={})

    runs = _RecordingRepository(run)
    messages = _RecordingRepository(message)
    tasks = _RecordingRepository(task)

    class Uow:
        chat_stream_runs = runs
        chat_messages = messages
        sac_tasks = tasks

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

    completed = MagicMock()
    failed = MagicMock()
    disconnected = MagicMock()
    task_status = MagicMock()
    monkeypatch.setattr(
        "app.services.chat.outcome.record_chat_stream_completed", completed
    )
    monkeypatch.setattr("app.services.chat.outcome.record_chat_stream_failed", failed)
    monkeypatch.setattr(
        "app.services.chat.outcome.record_chat_stream_disconnected", disconnected
    )
    monkeypatch.setattr(
        "app.services.chat.outcome.record_sac_task_status", task_status
    )
    monkeypatch.setattr(
        "app.core.audit.log_audit_event",
        lambda **_kwargs: None,
    )

    handler, _session = _handler(monkeypatch, Uow())
    prepared = _prepared(run_id, assistant_message_id=assistant_message_id)

    handler.mark_cancelled(prepared, "partial", 1.0)

    disconnected.assert_called_once()
    completed.assert_not_called()
    failed.assert_not_called()
    task_status.assert_called_once_with(TaskStatus.CANCELLED.value)

    # The run must leave STREAMING so it cannot get stuck in a running state.
    assert len(runs.update_calls) == 1
    _, run_values = runs.update_calls[0]
    assert run_values["status"] == ChatStreamStatus.DISCONNECTED
    assert run.status == ChatStreamStatus.DISCONNECTED

    _, task_values = tasks.update_calls[0]
    assert task_values["status"] == TaskStatus.CANCELLED
