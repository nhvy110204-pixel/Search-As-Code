"""Phase 0.5 contract tests: the budget is accounted per LLM step.

Before Phase 0.5 every ``on_chat_model_end`` event wrote the budget, so a
LangChain call that fired both ``on_llm_end`` and ``on_chat_model_end`` was
billed twice and the event loop was blocked by a database round trip.

These tests lock the new contract:

* one LLM call is billed exactly once, even when both end events fire,
* every LLM step is billed separately,
* the usage of a failed or cancelled stream is still written (via the
  residual flush in the ``finally`` block) and is never written twice.
"""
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


def _build_service(tmp_path, monkeypatch, project_id: uuid.UUID) -> ChatStreamService:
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
        messages=[
            {"role": "system", "content": "provider instructions"},
            {"role": "user", "content": "What does the policy say about leave?"},
        ],
        conversation_history=[],
    )


def _llm_end(run_id: str, input_tokens: int, output_tokens: int) -> dict:
    return {
        "event": "on_llm_end",
        "run_id": run_id,
        "metadata": {"langgraph_node": "finalizer"},
        "data": {
            "output": {
                "usage_metadata": {
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                }
            }
        },
    }


def _chat_model_end(run_id: str, input_tokens: int, output_tokens: int) -> dict:
    event = _llm_end(run_id, input_tokens, output_tokens)
    event["event"] = "on_chat_model_end"
    return event


def _graph_events(events: list[dict]):
    """LangGraph event generator that replays the given events."""

    async def generator(*args, **kwargs):
        for event in events:
            yield event

    return generator


async def _collect(service: ChatStreamService, prepared: PreparedChatStream):
    async def is_disconnected():
        return False

    return [event async for event in service.stream_events(prepared, is_disconnected)]


@pytest.mark.anyio
async def test_on_llm_end_and_on_chat_model_end_are_billed_once(
    tmp_path, monkeypatch
):
    """The same LLM call must never be billed twice."""
    run_id = uuid.uuid4()
    project_id = uuid.uuid4()
    service = _build_service(tmp_path, monkeypatch, project_id)
    prepared = _prepared(run_id)

    record_task_usage = AsyncMock(return_value=False)
    record_daily_usage = AsyncMock(return_value=False)

    events = [
        _llm_end("run-a", 100, 50),
        _chat_model_end("run-a", 100, 50),
    ]

    with patch(
        "app.graph.graphs.agent_graph.agent_graph.astream_events",
        side_effect=_graph_events(events),
    ), patch(
        "app.services.chat.stream.record_task_usage_async", record_task_usage
    ), patch(
        "app.services.chat.stream.record_platform_daily_usage_async",
        record_daily_usage,
    ):
        await _collect(service, prepared)

    assert record_task_usage.await_count == 1, (
        "one LLM call must produce exactly one budget write"
    )
    tokens = record_task_usage.await_args.args[1]
    assert tokens == 150
    assert record_task_usage.await_args.kwargs["count_step"] is True
    assert record_daily_usage.await_count == 1
    assert record_daily_usage.await_args.args[1] == 150


@pytest.mark.anyio
async def test_every_llm_step_is_billed_separately(tmp_path, monkeypatch):
    """Two LLM calls produce two budget writes - one per step."""
    run_id = uuid.uuid4()
    project_id = uuid.uuid4()
    service = _build_service(tmp_path, monkeypatch, project_id)
    prepared = _prepared(run_id)

    record_task_usage = AsyncMock(return_value=False)

    events = [
        _llm_end("run-a", 100, 50),
        _chat_model_end("run-a", 100, 50),
        _llm_end("run-b", 20, 10),
        _chat_model_end("run-b", 20, 10),
    ]

    with patch(
        "app.graph.graphs.agent_graph.agent_graph.astream_events",
        side_effect=_graph_events(events),
    ), patch(
        "app.services.chat.stream.record_task_usage_async", record_task_usage
    ), patch(
        "app.services.chat.stream.record_platform_daily_usage_async",
        AsyncMock(return_value=False),
    ):
        await _collect(service, prepared)

    assert record_task_usage.await_count == 2
    assert [call.args[1] for call in record_task_usage.await_args_list] == [150, 30]
    assert all(
        call.kwargs["count_step"] is True
        for call in record_task_usage.await_args_list
    )


@pytest.mark.anyio
async def test_pending_usage_is_flushed_when_the_step_write_fails(
    tmp_path, monkeypatch
):
    """A failed budget write must not lose the usage of the step."""
    run_id = uuid.uuid4()
    project_id = uuid.uuid4()
    service = _build_service(tmp_path, monkeypatch, project_id)
    prepared = _prepared(run_id)

    written: list[int] = []
    calls: list[int] = []

    async def flaky_record(task_id, tokens, cost_usd, *, count_step=True):
        calls.append(tokens)
        if len(calls) == 1:
            raise RuntimeError("database is down")
        written.append(tokens)
        return False

    events = [_llm_end("run-a", 100, 50)]

    with patch(
        "app.graph.graphs.agent_graph.agent_graph.astream_events",
        side_effect=_graph_events(events),
    ), patch(
        "app.services.chat.stream.record_task_usage_async", flaky_record
    ), patch(
        "app.services.chat.stream.record_platform_daily_usage_async",
        AsyncMock(return_value=False),
    ):
        await _collect(service, prepared)

    assert calls, "the step write must have been attempted"
    assert written == [150], "the residual flush must persist the pending usage"
    assert len(written) == 1, "the usage must not be written twice"


@pytest.mark.anyio
async def test_usage_is_billed_once_when_the_stream_is_cancelled(
    tmp_path, monkeypatch
):
    """A cancelled stream keeps the accounting and never bills twice."""
    run_id = uuid.uuid4()
    project_id = uuid.uuid4()
    service = _build_service(tmp_path, monkeypatch, project_id)
    prepared = _prepared(run_id)

    record_task_usage = AsyncMock(return_value=False)

    async def cancelling_graph(*args, **kwargs):
        yield _llm_end("run-a", 100, 50)
        raise asyncio.CancelledError()

    with patch(
        "app.graph.graphs.agent_graph.agent_graph.astream_events",
        side_effect=cancelling_graph,
    ), patch(
        "app.services.chat.stream.record_task_usage_async", record_task_usage
    ), patch(
        "app.services.chat.stream.record_platform_daily_usage_async",
        AsyncMock(return_value=False),
    ):
        with pytest.raises(asyncio.CancelledError):
            await _collect(service, prepared)

    assert record_task_usage.await_count == 1
    assert record_task_usage.await_args.args[1] == 150


@pytest.mark.anyio
async def test_events_without_a_run_id_are_billed_separately(tmp_path, monkeypatch):
    """An event without a run id must not be dropped from the accounting.

    Collapsing every anonymous event into a single bucket would bill only the
    first LLM call and silently weaken the quota control.
    """
    run_id = uuid.uuid4()
    project_id = uuid.uuid4()
    service = _build_service(tmp_path, monkeypatch, project_id)
    prepared = _prepared(run_id)

    record_task_usage = AsyncMock(return_value=False)

    first = _llm_end("run-a", 100, 50)
    second = _llm_end("run-a", 20, 10)
    # Both events lost their run id - they must not share a bucket.
    first.pop("run_id")
    second.pop("run_id")

    events = [first, second]

    with patch(
        "app.graph.graphs.agent_graph.agent_graph.astream_events",
        side_effect=_graph_events(events),
    ), patch(
        "app.services.chat.stream.record_task_usage_async", record_task_usage
    ), patch(
        "app.services.chat.stream.record_platform_daily_usage_async",
        AsyncMock(return_value=False),
    ):
        await _collect(service, prepared)

    assert [call.args[1] for call in record_task_usage.await_args_list] == [150, 30], (
        "every LLM call without a run id must be billed on its own"
    )


@pytest.mark.anyio
async def test_budget_exceeded_stops_the_stream(tmp_path, monkeypatch):
    """The budget guard still raises at the same point in the stream."""
    run_id = uuid.uuid4()
    project_id = uuid.uuid4()
    service = _build_service(tmp_path, monkeypatch, project_id)
    prepared = _prepared(run_id)

    record_task_usage = AsyncMock(return_value=True)
    mark_exceeded = AsyncMock()

    events = [_llm_end("run-a", 100, 50)]

    with patch(
        "app.graph.graphs.agent_graph.agent_graph.astream_events",
        side_effect=_graph_events(events),
    ), patch(
        "app.services.chat.stream.record_task_usage_async", record_task_usage
    ), patch(
        "app.services.chat.stream.record_platform_daily_usage_async",
        AsyncMock(return_value=False),
    ), patch(
        "app.services.chat.stream.mark_task_budget_exceeded_async", mark_exceeded
    ):
        streamed = await _collect(service, prepared)

    error_events = [
        event for event in streamed if event["event"] == "error"
    ]
    assert error_events, "an exceeded budget must end the stream with an error"
    assert '"budget_exceeded"' in error_events[-1]["data"]
    service.outcome.mark_failed.assert_called_once()
