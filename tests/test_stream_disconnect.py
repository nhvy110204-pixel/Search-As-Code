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
async def test_client_disconnect_settles_disconnected_exactly_once(
    monkeypatch, tmp_path
):
    """Phase 2: is_disconnected flip settles DISCONNECTED once, no double write."""
    run_id = uuid.uuid4()
    project_id = uuid.uuid4()
    service = _service(monkeypatch, tmp_path, project_id)
    prepared = _prepared(run_id)

    async def graph(*args, **kwargs):
        yield {
            "event": "on_chain_start",
            "metadata": {"langgraph_node": "planner"},
            "data": {},
        }
        await asyncio.sleep(0.05)
        yield {
            "event": "on_chain_end",
            "metadata": {"langgraph_node": "planner"},
            "data": {},
        }
        # If the loop fails to stop, this raise would settle a second time.
        raise asyncio.CancelledError()

    polls = {"n": 0}

    async def is_disconnected():
        polls["n"] += 1
        return polls["n"] > 1

    with patch(
        "app.graph.graphs.agent_graph.agent_graph.astream_events",
        side_effect=graph,
    ):
        events = [
            event
            async for event in service.stream_events(prepared, is_disconnected)
        ]

    service.outcome.mark_disconnected.assert_called_once()
    service.outcome.mark_cancelled.assert_not_called()
    service.outcome.mark_failed.assert_not_called()
    service.outcome.mark_completed.assert_not_called()
    serialized = "".join(event["data"] for event in events)
    assert '"disconnected"' in serialized
    # Phase 3 review fix: settle event ids must stay strictly increasing
    # even on the simple_rag path (whose events are numbered downstream).
    ids = [int(event["id"]) for event in events]
    assert ids == sorted(ids) and len(set(ids)) == len(ids)


@pytest.mark.anyio
async def test_total_timeout_interrupts_hung_graph_without_events(
    monkeypatch, tmp_path
):
    """Phase 3 review fix: deadline races anext, not just event boundaries."""
    import time as _time

    from app.config.settings import settings

    run_id = uuid.uuid4()
    project_id = uuid.uuid4()
    service = _service(monkeypatch, tmp_path, project_id)
    prepared = _prepared(run_id)
    monkeypatch.setattr(settings, "CHAT_STREAM_TOTAL_TIMEOUT_SECONDS", 0.05)

    async def graph(*args, **kwargs):
        yield {
            "event": "on_chain_start",
            "metadata": {"langgraph_node": "planner"},
            "data": {},
        }
        await asyncio.sleep(30)  # hung node emits nothing further
        yield {"event": "on_chain_end", "metadata": {}, "data": {}}

    with patch(
        "app.graph.graphs.agent_graph.agent_graph.astream_events",
        side_effect=graph,
    ):
        started = _time.perf_counter()
        events = [
            event
            async for event in service.stream_events(
                prepared, AsyncMock(return_value=False)
            )
        ]
        elapsed = _time.perf_counter() - started

    assert elapsed < 2.0
    service.outcome.mark_failed.assert_called_once()
    assert service.outcome.mark_failed.call_args.args[2] == "stream_timeout"
    ids = [int(event["id"]) for event in events]
    assert ids == sorted(ids) and len(set(ids)) == len(ids)
    assert '"stream_timeout"' in "".join(e["data"] for e in events)


@pytest.mark.anyio
async def test_fallback_branch_cancel_settles_with_monotonic_ids(
    monkeypatch, tmp_path
):
    """Cancel during direct-RAG fallback: settle id follows fallback ids."""
    run_id = uuid.uuid4()
    project_id = uuid.uuid4()
    service = _service(monkeypatch, tmp_path, project_id)
    prepared = _prepared(run_id)

    async def graph(*args, **kwargs):
        yield {
            "event": "on_chain_start",
            "metadata": {"langgraph_node": "planner"},
            "data": {},
        }
        raise RuntimeError("graph unavailable")

    async def fake_fallback_events(**kwargs):
        yield {"id": "10", "event": "agent.plan", "data": "{}"}
        yield {"id": "11", "event": "message.delta", "data": "{}"}
        await asyncio.sleep(0.05)
        yield {"id": "12", "event": "message.done", "data": "{}"}

    async def fake_stream_events(**kwargs):
        return fake_fallback_events()

    service.direct_rag_fallback.stream_events = fake_stream_events
    polls = {"n": 0}

    async def is_disconnected():
        polls["n"] += 1
        return polls["n"] > 2

    with patch(
        "app.graph.graphs.agent_graph.agent_graph.astream_events",
        side_effect=graph,
    ):
        events = [
            event
            async for event in service.stream_events(prepared, is_disconnected)
        ]

    service.outcome.mark_disconnected.assert_called_once()
    ids = [int(event["id"]) for event in events]
    assert ids == sorted(ids) and len(set(ids)) == len(ids)
    assert '"disconnected"' in "".join(e["data"] for e in events)


@pytest.mark.anyio
async def test_total_timeout_settles_stream_timeout_once(monkeypatch, tmp_path):
    """Phase 2: CHAT_STREAM_TOTAL_TIMEOUT_SECONDS expiry settles as timeout."""
    from app.config.settings import settings

    run_id = uuid.uuid4()
    project_id = uuid.uuid4()
    service = _service(monkeypatch, tmp_path, project_id)
    prepared = _prepared(run_id)
    monkeypatch.setattr(settings, "CHAT_STREAM_TOTAL_TIMEOUT_SECONDS", 0.05)

    async def graph(*args, **kwargs):
        yield {
            "event": "on_chain_start",
            "metadata": {"langgraph_node": "planner"},
            "data": {},
        }
        await asyncio.sleep(0.15)
        yield {
            "event": "on_chain_end",
            "metadata": {"langgraph_node": "planner"},
            "data": {},
        }

    with patch(
        "app.graph.graphs.agent_graph.agent_graph.astream_events",
        side_effect=graph,
    ):
        events = [
            event
            async for event in service.stream_events(
                prepared, AsyncMock(return_value=False)
            )
        ]

    service.outcome.mark_failed.assert_called_once()
    args, _kwargs = service.outcome.mark_failed.call_args
    # mark_failed(prepared, content, error_code, ...)
    assert args[2] == "stream_timeout"
    service.outcome.mark_disconnected.assert_not_called()
    service.outcome.mark_cancelled.assert_not_called()
    service.outcome.mark_completed.assert_not_called()
    serialized = "".join(event["data"] for event in events)
    assert '"stream_timeout"' in serialized


@pytest.mark.anyio
async def test_total_timeout_interrupts_a_silent_hung_graph(monkeypatch, tmp_path):
    """Phase 2 review fix: deadline fires even when the graph emits nothing."""
    import time as _time

    from app.config.settings import settings

    run_id = uuid.uuid4()
    project_id = uuid.uuid4()
    service = _service(monkeypatch, tmp_path, project_id)
    prepared = _prepared(run_id)
    monkeypatch.setattr(settings, "CHAT_STREAM_TOTAL_TIMEOUT_SECONDS", 0.05)

    async def graph(*args, **kwargs):
        yield {
            "event": "on_chain_start",
            "metadata": {"langgraph_node": "planner"},
            "data": {},
        }
        await asyncio.sleep(30)  # hung node: no events at all
        yield {"event": "on_chain_end", "metadata": {}, "data": {}}

    with patch(
        "app.graph.graphs.agent_graph.agent_graph.astream_events",
        side_effect=graph,
    ):
        started = _time.perf_counter()
        events = [
            event
            async for event in service.stream_events(
                prepared, AsyncMock(return_value=False)
            )
        ]
        elapsed = _time.perf_counter() - started

    assert elapsed < 2.0
    service.outcome.mark_failed.assert_called_once()
    assert service.outcome.mark_failed.call_args.args[2] == "stream_timeout"
    assert '"stream_timeout"' in "".join(e["data"] for e in events)


@pytest.mark.anyio
async def test_simple_rag_branch_honours_cancellation(monkeypatch, tmp_path):
    """Phase 2 review fix: the simple_rag branch polls the controller too."""
    run_id = uuid.uuid4()
    project_id = uuid.uuid4()
    service = _service(monkeypatch, tmp_path, project_id)
    prepared = _prepared(run_id)

    async def fake_fallback_events(**kwargs):
        yield {"id": "1", "event": "agent.plan", "data": "{}"}
        await asyncio.sleep(0.05)
        yield {"id": "2", "event": "message.delta", "data": "{}"}

    async def fake_stream_events(**kwargs):
        return fake_fallback_events()

    service.direct_rag_fallback.stream_events = fake_stream_events
    polls = {"n": 0}

    async def is_disconnected():
        polls["n"] += 1
        return polls["n"] > 1

    with patch(
        "app.services.chat.stream.should_use_simple_rag", return_value=True
    ):
        events = [
            event
            async for event in service.stream_events(prepared, is_disconnected)
        ]

    service.outcome.mark_disconnected.assert_called_once()
    service.outcome.mark_failed.assert_not_called()
    assert '"disconnected"' in "".join(e["data"] for e in events)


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
