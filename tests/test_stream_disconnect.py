"""Phase 0 contract tests for SSE cancellation and disconnect handling."""
from __future__ import annotations

import asyncio
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.schemas.dto.chat import PreparedChatStream
from app.services.chat.stream import ChatStreamService


class MockRedis:
    def __init__(self):
        self.store: dict[str, str] = {}

    def get(self, key):
        return self.store.get(key)

    def exists(self, key):
        return 1 if key in self.store else 0

    def setex(self, key, ttl, value):
        self.store[key] = value
        return True

    def delete(self, key):
        return self.store.pop(key, None)

    def zrem(self, *_args):
        return 1


def _service(monkeypatch, tmp_path, project_id: uuid.UUID) -> ChatStreamService:
    mock_db = MagicMock()
    mock_session_factory = MagicMock()
    mock_db_session = MagicMock()
    mock_session_factory.return_value = mock_db_session

    mock_chat_session = MagicMock()
    mock_chat_session.project_id = project_id
    mock_db_session.execute.return_value.scalars.return_value.first.return_value = (
        mock_chat_session
    )
    mock_db_session.query().filter().first.return_value = mock_chat_session

    service = ChatStreamService(db=mock_db, session_factory=mock_session_factory)
    service.outcome = MagicMock()
    monkeypatch.setattr(
        "app.services.chat.stream.tempfile.gettempdir", lambda: str(tmp_path)
    )
    monkeypatch.setattr(
        "app.services.core.redis_service.redis_cache_service.redis",
        MockRedis(),
    )
    return service


def _prepared(run_id: uuid.UUID) -> PreparedChatStream:
    return PreparedChatStream(
        run_id=run_id,
        user_id=uuid.uuid4(),
        session_id=uuid.uuid4(),
        user_message_id=uuid.uuid4(),
        assistant_message_id=uuid.uuid4(),
        messages=[{"role": "user", "content": "Summarize the policy"}],
        sac_task_id=run_id,
    )


@pytest.mark.anyio
async def test_cancelled_error_settles_run_as_disconnected(monkeypatch, tmp_path):
    """A cancelled SSE generator must persist a terminal state before re-raising."""
    run_id = uuid.uuid4()
    project_id = uuid.uuid4()
    service = _service(monkeypatch, tmp_path, project_id)
    prepared = _prepared(run_id)

    async def exploding_graph(*args, **kwargs):
        raise asyncio.CancelledError()
        yield  # pragma: no cover - generator marker

    with patch(
        "app.graph.graphs.agent_graph.agent_graph.astream_events",
        side_effect=exploding_graph,
    ):
        with pytest.raises(asyncio.CancelledError):
            async for _event in service.stream_events(prepared, AsyncMock(return_value=False)):
                pass

    service.outcome.mark_disconnected.assert_called_once()
    service.outcome.mark_cancelled.assert_not_called()
    service.outcome.mark_failed.assert_not_called()
    service.outcome.mark_completed.assert_not_called()


@pytest.mark.anyio
async def test_cancelled_error_marks_cancelled_when_user_cancelled(
    monkeypatch, tmp_path
):
    """A user-cancelled run must be marked cancelled, not disconnected."""
    run_id = uuid.uuid4()
    project_id = uuid.uuid4()
    service = _service(monkeypatch, tmp_path, project_id)
    prepared = _prepared(run_id)

    async def exploding_graph(*args, **kwargs):
        raise asyncio.CancelledError()
        yield  # pragma: no cover - generator marker

    with patch(
        "app.graph.graphs.agent_graph.agent_graph.astream_events",
        side_effect=exploding_graph,
    ), patch(
        "app.services.chat.stream.stream_state_manager.is_cancelled",
        return_value=True,
    ):
        with pytest.raises(asyncio.CancelledError):
            async for _event in service.stream_events(prepared, AsyncMock(return_value=False)):
                pass

    service.outcome.mark_cancelled.assert_called_once()
    service.outcome.mark_disconnected.assert_not_called()


@pytest.mark.anyio
async def test_missing_project_id_yields_invalid_session_error(
    monkeypatch, tmp_path
):
    run_id = uuid.uuid4()
    service = _service(monkeypatch, tmp_path, uuid.uuid4())
    prepared = _prepared(run_id)

    mock_chat_session = MagicMock()
    mock_chat_session.project_id = None
    service.session_factory.return_value.execute.return_value.scalars.return_value.first.return_value = (
        mock_chat_session
    )

    events = []
    async for event in service.stream_events(prepared, AsyncMock(return_value=False)):
        events.append(event)

    assert len(events) == 1
    payload = events[0]["data"]
    assert '"invalid_session"' in payload


@pytest.mark.anyio
async def test_invalid_project_id_yields_invalid_session_error(monkeypatch, tmp_path):
    run_id = uuid.uuid4()
    service = _service(monkeypatch, tmp_path, uuid.uuid4())
    prepared = _prepared(run_id)

    mock_chat_session = MagicMock()
    mock_chat_session.project_id = "not-a-uuid"
    service.session_factory.return_value.execute.return_value.scalars.return_value.first.return_value = (
        mock_chat_session
    )

    events = []
    async for event in service.stream_events(prepared, AsyncMock(return_value=False)):
        events.append(event)

    assert len(events) == 1
    assert '"invalid_session"' in events[0]["data"]
