"""Phase 0 contract tests for SSE cancellation and disconnect handling."""
from __future__ import annotations

import asyncio
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.config.settings import settings
from app.core.llm.types import LLMError, LLMFailureCode
from app.schemas.dto.chat import PreparedChatStream
from app.services.agent.runtime.loop import AgentLoopRunner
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


class MinimalHost:
    """Protocol-complete host; override single steps per scenario."""

    async def planner(self, state, config=None):
        return {}

    async def reasoner(self, state, config=None):
        return {"_pending_code": "print('Code')"}

    async def executor(self, state, config=None):
        return {"execution_status": "completed", "current_turn": 1}

    async def execution_validator(self, state, config=None):
        return {}

    async def observer(self, state, config=None):
        return {"is_complete": True, "stop_reason": "completed"}

    async def finalizer(self, state, config=None):
        return {"final_answer": "Final [1]"}

    async def citation_validator(self, state, config=None):
        return {"unverified_claims": None, "validated_evidence": []}

    async def memory_extractor(self, state, config=None):
        return {}


class HangingReasonerHost(MinimalHost):
    async def reasoner(self, state, config=None):
        await asyncio.sleep(30)
        return {}


class SlowPlannerHost(MinimalHost):
    async def planner(self, state, config=None):
        await asyncio.sleep(0.15)
        return {}


class ExplodingReasonerHost(MinimalHost):
    async def reasoner(self, state, config=None):
        raise asyncio.CancelledError()


class FailingReasonerHost(MinimalHost):
    async def reasoner(self, state, config=None):
        raise LLMError(LLMFailureCode.RATE_LIMITED, "provider unavailable")


class HangingFinalizerHost(MinimalHost):
    async def finalizer(self, state, config=None):
        await asyncio.sleep(30)
        return {}


class HangingMemoryHost(MinimalHost):
    async def memory_extractor(self, state, config=None):
        await asyncio.sleep(30)
        return {}


class EmptyFinalizerHost(MinimalHost):
    async def finalizer(self, state, config=None):
        return {"final_answer": ""}


def _install_host(monkeypatch, host):
    def factory(bus, cancellation):
        return AgentLoopRunner(host=host, bus=bus, cancellation=cancellation)

    monkeypatch.setattr("app.services.chat.stream._create_native_runner", factory)


async def _drive_until_cancelled(service, prepared, delay: float = 0.5) -> list:
    """Drive the public stream, then simulate the ASGI client drop by
    cancelling the consuming task (the pump detaches the producer; the
    grace watchdog settles it). Returns the events seen before the drop."""
    async def never_disconnected():
        return False

    events: list = []

    async def drive():
        async for event in service.stream_events(prepared, never_disconnected):
            events.append(event)

    drive_task = asyncio.create_task(drive())
    await asyncio.sleep(delay)
    drive_task.cancel()
    try:
        await drive_task
    except asyncio.CancelledError:
        pass
    return events


async def _wait_until(predicate, attempts: int = 30) -> bool:
    for _ in range(attempts):
        if predicate():
            return True
        await asyncio.sleep(0.1)
    return predicate()


@pytest.mark.anyio
async def test_cancelled_error_settles_run_as_disconnected(monkeypatch, tmp_path):
    """A runner CancelledError must persist a terminal disconnected state.

    With the pump architecture the producer's CancelledError is contained:
    the inner stream settles the run, the pump finishes, and the public
    consumer simply ends (there is no live client to re-raise into)."""
    run_id = uuid.uuid4()
    project_id = uuid.uuid4()
    service = _service(monkeypatch, tmp_path, project_id)
    prepared = _prepared(run_id)
    _install_host(monkeypatch, ExplodingReasonerHost())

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
    """A user-cancelled run must be marked cancelled, not disconnected.

    The user flag is an internal cancellation source (the SSE client is
    still connected, e.g. the stop button), so the stream settles with a
    ``cancelled`` error event and ends normally — unlike an ASGI-level
    generator cancellation, which still propagates after settling.
    """
    run_id = uuid.uuid4()
    project_id = uuid.uuid4()
    service = _service(monkeypatch, tmp_path, project_id)
    prepared = _prepared(run_id)

    _install_host(monkeypatch, ExplodingReasonerHost())

    with patch(
        "app.services.chat.stream.stream_state_manager.is_cancelled",
        return_value=True,
    ):
        events = [
            event
            async for event in service.stream_events(
                prepared, AsyncMock(return_value=False)
            )
        ]

    service.outcome.mark_cancelled.assert_called_once()
    service.outcome.mark_disconnected.assert_not_called()
    assert '"cancelled"' in "".join(event["data"] for event in events)


@pytest.mark.anyio
async def test_client_disconnect_settles_disconnected_exactly_once(
    monkeypatch, tmp_path
):
    """Client drop (ASGI cancels the consumer) detaches the producer; the
    grace watchdog settles DISCONNECTED exactly once, no double write."""
    run_id = uuid.uuid4()
    project_id = uuid.uuid4()
    service = _service(monkeypatch, tmp_path, project_id)
    prepared = _prepared(run_id)

    # The reasoner hangs after the planner completed; the drop must settle
    # the run exactly once instead of letting it run to a timeout.
    _install_host(monkeypatch, HangingReasonerHost())
    monkeypatch.setattr(settings, "CHAT_STREAM_DISCONNECT_GRACE_SECONDS", 0.2)

    events = await _drive_until_cancelled(service, prepared)

    assert await _wait_until(lambda: service.outcome.mark_disconnected.called)
    service.outcome.mark_disconnected.assert_called_once()
    service.outcome.mark_cancelled.assert_not_called()
    service.outcome.mark_failed.assert_not_called()
    service.outcome.mark_completed.assert_not_called()
    # Event ids stay strictly increasing for everything the client saw.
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

    _install_host(monkeypatch, HangingReasonerHost())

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
    """Cancel during direct-RAG fallback: the detached producer settles
    disconnected exactly once; ids seen by the client stay monotonic."""
    run_id = uuid.uuid4()
    project_id = uuid.uuid4()
    service = _service(monkeypatch, tmp_path, project_id)
    prepared = _prepared(run_id)

    # Turn-1 provider failure is recoverable -> direct-RAG fallback branch.

    async def fake_fallback_events(**kwargs):
        yield {"id": "10", "event": "agent.plan", "data": "{}"}
        yield {"id": "11", "event": "message.delta", "data": "{}"}
        await asyncio.sleep(30)
        yield {"id": "12", "event": "message.done", "data": "{}"}

    async def fake_stream_events(**kwargs):
        return fake_fallback_events()

    service.direct_rag_fallback.stream_events = fake_stream_events
    monkeypatch.setattr(settings, "CHAT_STREAM_DISCONNECT_GRACE_SECONDS", 0.2)

    _install_host(monkeypatch, FailingReasonerHost())
    events = await _drive_until_cancelled(service, prepared)

    assert await _wait_until(lambda: service.outcome.mark_disconnected.called)
    service.outcome.mark_disconnected.assert_called_once()
    ids = [int(event["id"]) for event in events]
    assert ids == sorted(ids) and len(set(ids)) == len(ids)


@pytest.mark.anyio
async def test_total_timeout_settles_stream_timeout_once(monkeypatch, tmp_path):
    """Phase 2: CHAT_STREAM_TOTAL_TIMEOUT_SECONDS expiry settles as timeout."""
    from app.config.settings import settings

    run_id = uuid.uuid4()
    project_id = uuid.uuid4()
    service = _service(monkeypatch, tmp_path, project_id)
    prepared = _prepared(run_id)
    monkeypatch.setattr(settings, "CHAT_STREAM_TOTAL_TIMEOUT_SECONDS", 0.05)

    _install_host(monkeypatch, SlowPlannerHost())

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

    _install_host(monkeypatch, HangingReasonerHost())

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
async def test_total_timeout_during_synthesis_settles_timeout(monkeypatch, tmp_path):
    """Deadline fires while the finalizer hangs (synthesis, not search)."""
    import time as _time

    from app.config.settings import settings

    run_id = uuid.uuid4()
    service = _service(monkeypatch, tmp_path, uuid.uuid4())
    prepared = _prepared(run_id)
    monkeypatch.setattr(settings, "CHAT_STREAM_TOTAL_TIMEOUT_SECONDS", 0.05)
    _install_host(monkeypatch, HangingFinalizerHost())

    started = _time.perf_counter()
    events = [
        event
        async for event in service.stream_events(
            prepared, AsyncMock(return_value=False)
        )
    ]
    assert _time.perf_counter() - started < 2.0

    service.outcome.mark_failed.assert_called_once()
    assert service.outcome.mark_failed.call_args.args[2] == "stream_timeout"
    assert "message.delta" not in [event["event"] for event in events]
    ids = [int(event["id"]) for event in events]
    assert ids == sorted(ids) and len(set(ids)) == len(ids)


@pytest.mark.anyio
async def test_disconnect_during_memory_extraction_settles_disconnected(
    monkeypatch, tmp_path
):
    """Cancel while post-answer memory extraction hangs: the buffered
    delta must never reach the client and the run settles disconnected."""
    import time as _time

    run_id = uuid.uuid4()
    service = _service(monkeypatch, tmp_path, uuid.uuid4())
    prepared = _prepared(run_id)
    _install_host(monkeypatch, HangingMemoryHost())
    monkeypatch.setattr(settings, "CHAT_STREAM_DISCONNECT_GRACE_SECONDS", 0.2)

    started = _time.perf_counter()
    events = await _drive_until_cancelled(service, prepared)
    assert await _wait_until(lambda: service.outcome.mark_disconnected.called)
    assert _time.perf_counter() - started < 3.0

    service.outcome.mark_disconnected.assert_called_once()
    service.outcome.mark_completed.assert_not_called()
    assert "message.delta" not in [event["event"] for event in events]
    ids = [int(event["id"]) for event in events]
    assert ids == sorted(ids) and len(set(ids)) == len(ids)


@pytest.mark.anyio
async def test_empty_final_answer_settles_as_agent_failure(monkeypatch, tmp_path):
    """Stream-level mapping of an empty synthesized answer: terminal
    agent_failure settlement, no delta, no completed outcome."""
    run_id = uuid.uuid4()
    service = _service(monkeypatch, tmp_path, uuid.uuid4())
    prepared = _prepared(run_id)
    _install_host(monkeypatch, EmptyFinalizerHost())

    events = [
        event
        async for event in service.stream_events(
            prepared, AsyncMock(return_value=False)
        )
    ]

    assert events[-1]["event"] == "error"
    assert '"agent_failure"' in events[-1]["data"]
    assert "message.delta" not in [event["event"] for event in events]
    service.outcome.mark_failed.assert_called_once()
    assert service.outcome.mark_failed.call_args.args[2] == "agent_failure"
    service.outcome.mark_completed.assert_not_called()


@pytest.mark.anyio
async def test_simple_rag_branch_honours_cancellation(monkeypatch, tmp_path):
    """Phase 2 review fix: a client drop mid-simple_rag detaches the
    producer and the grace watchdog settles it disconnected once."""
    run_id = uuid.uuid4()
    project_id = uuid.uuid4()
    service = _service(monkeypatch, tmp_path, project_id)
    prepared = _prepared(run_id)

    async def fake_fallback_events(**kwargs):
        yield {"id": "1", "event": "agent.plan", "data": "{}"}
        await asyncio.sleep(30)
        yield {"id": "2", "event": "message.delta", "data": "{}"}

    async def fake_stream_events(**kwargs):
        return fake_fallback_events()

    service.direct_rag_fallback.stream_events = fake_stream_events
    monkeypatch.setattr(settings, "SIMPLE_RAG_ENABLED", True)
    monkeypatch.setattr(settings, "CHAT_STREAM_DISCONNECT_GRACE_SECONDS", 0.2)

    with patch(
        "app.services.chat.stream.should_use_simple_rag", return_value=True
    ):
        await _drive_until_cancelled(service, prepared)

    assert await _wait_until(lambda: service.outcome.mark_disconnected.called)
    service.outcome.mark_disconnected.assert_called_once()
    service.outcome.mark_failed.assert_not_called()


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
