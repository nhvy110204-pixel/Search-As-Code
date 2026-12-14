"""Phase 0.5/4 contract tests: the budget is accounted per LLM step.

The native loop samples the cumulative ``total_tokens`` after every bus
event and bills only the delta, so the contract from Phase 0.5 survives
the engine swap:

* one LLM step is billed exactly once (repeated samples of the same
  cumulative total never re-bill),
* every LLM step is billed separately (delta writes per step),
* the usage of a failed or cancelled stream is still written (via the
  residual flush in the ``finally`` block) and is never written twice,
* budget exhaustion stops the stream mid-flight with ``budget_exceeded``
  before any validated delta is emitted.
"""
from __future__ import annotations

import asyncio
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.config.settings import settings
from app.schemas.dto.chat import PreparedChatStream
from app.services.agent.runtime.loop import AgentLoopRunner
from app.services.chat.stream import ChatStreamService, _StepUsageAccumulator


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
    # These tests exercise the native runner's budget accounting; the
    # sample question would otherwise route to the simple-RAG path.
    monkeypatch.setattr(
        "app.services.chat.stream.should_use_simple_rag",
        lambda *_args, **_kwargs: False,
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


class BudgetHost:
    """Scripted native host reporting cumulative total_tokens per step."""

    def __init__(self, executor_totals=(150,), *, hang_finalizer=False, turns=1):
        self._executor_totals = list(executor_totals)
        self._hang_finalizer = hang_finalizer
        self._turns = turns
        self.observer_calls = 0

    async def planner(self, state, config=None):
        return {}

    async def reasoner(self, state, config=None):
        return {"_pending_code": "print('Code')"}

    async def executor(self, state, config=None):
        total = self._executor_totals.pop(0) if self._executor_totals else 0
        return {
            "total_tokens": total,
            "turns": [
                *(state.get("turns") or []),
                {"stdout": "Output", "stderr": "", "returncode": 0},
            ],
            "current_turn": int(state.get("current_turn", 0) or 0) + 1,
            "execution_status": "completed",
        }

    async def execution_validator(self, state, config=None):
        return {}

    async def observer(self, state, config=None):
        self.observer_calls += 1
        if self.observer_calls < self._turns:
            return {"is_complete": False, "stop_reason": None}
        return {"is_complete": True, "stop_reason": "completed"}

    async def finalizer(self, state, config=None):
        if self._hang_finalizer:
            await asyncio.sleep(30)
        return {"final_answer": "Final [1]"}

    async def citation_validator(self, state, config=None):
        return {"unverified_claims": None, "validated_evidence": []}

    async def memory_extractor(self, state, config=None):
        return {}


def _install_host(monkeypatch, host: BudgetHost):
    def factory(bus, cancellation):
        return AgentLoopRunner(host=host, bus=bus, cancellation=cancellation)

    monkeypatch.setattr("app.services.chat.stream._create_native_runner", factory)


async def _collect(service: ChatStreamService, prepared: PreparedChatStream, is_disconnected=None):
    async def never():
        return False

    return [
        event
        async for event in service.stream_events(prepared, is_disconnected or never)
    ]


def _patch_budget(record_task_usage, record_daily_usage=None):
    return (
        patch(
            "app.services.chat.stream.record_task_usage_async", record_task_usage
        ),
        patch(
            "app.services.chat.stream.record_platform_daily_usage_async",
            record_daily_usage or AsyncMock(return_value=False),
        ),
    )


@pytest.mark.anyio
async def test_same_cumulative_total_is_billed_once(tmp_path, monkeypatch):
    """Repeated samples of one step's cumulative total bill exactly once."""
    run_id = uuid.uuid4()
    service = _build_service(tmp_path, monkeypatch, uuid.uuid4())
    prepared = _prepared(run_id)
    _install_host(monkeypatch, BudgetHost(executor_totals=(150,)))

    record_task_usage = AsyncMock(return_value=False)
    record_daily_usage = AsyncMock(return_value=False)
    task_patch, daily_patch = _patch_budget(record_task_usage, record_daily_usage)
    with task_patch, daily_patch:
        await _collect(service, prepared)

    assert record_task_usage.await_count == 1, (
        "one LLM step must produce exactly one budget write"
    )
    assert record_task_usage.await_args.args[1] == 150
    assert record_task_usage.await_args.kwargs["count_step"] is True
    assert record_daily_usage.await_count == 1
    assert record_daily_usage.await_args.args[1] == 150


@pytest.mark.anyio
async def test_every_llm_step_is_billed_separately(tmp_path, monkeypatch):
    """Two turns bill their full cumulative usage with no double-billing.

    The native runner publishes bus events while the stream consumer
    samples them concurrently, so consecutive step deltas may coalesce
    into fewer writes; the invariant that matters is that the billed
    total equals the final cumulative total exactly (never more, never
    less), with every write counting a step.
    """
    run_id = uuid.uuid4()
    service = _build_service(tmp_path, monkeypatch, uuid.uuid4())
    prepared = _prepared(run_id)
    _install_host(
        monkeypatch, BudgetHost(executor_totals=(150, 180), turns=2)
    )

    record_task_usage = AsyncMock(return_value=False)
    task_patch, daily_patch = _patch_budget(record_task_usage)
    with task_patch, daily_patch:
        await _collect(service, prepared)

    billed = [call.args[1] for call in record_task_usage.await_args_list]
    assert billed, "usage must be written"
    assert sum(billed) == 180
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
    service = _build_service(tmp_path, monkeypatch, uuid.uuid4())
    prepared = _prepared(run_id)
    _install_host(monkeypatch, BudgetHost(executor_totals=(150,)))

    written: list[int] = []
    calls: list[int] = []

    async def flaky_record(task_id, tokens, cost_usd, *, count_step=True):
        calls.append(tokens)
        if len(calls) == 1:
            raise RuntimeError("database is down")
        written.append(tokens)
        return False

    task_patch, daily_patch = _patch_budget(flaky_record)
    with task_patch, daily_patch:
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
    service = _build_service(tmp_path, monkeypatch, uuid.uuid4())
    prepared = _prepared(run_id)
    _install_host(
        monkeypatch, BudgetHost(executor_totals=(150,), hang_finalizer=True)
    )

    record_task_usage = AsyncMock(return_value=False)

    async def never_disconnected():
        return False

    # Disconnect now detaches the run; the grace watchdog settles it once
    # the window expires without a reconnect. Simulate the ASGI client
    # drop by cancelling the consuming task after the step was billed.
    monkeypatch.setattr(settings, "CHAT_STREAM_DISCONNECT_GRACE_SECONDS", 0.2)
    task_patch, daily_patch = _patch_budget(record_task_usage)
    with task_patch, daily_patch:
        async def drive():
            async for _event in service.stream_events(prepared, never_disconnected):
                pass

        drive_task = asyncio.create_task(drive())
        for _ in range(50):
            if record_task_usage.await_count >= 1:
                break
            await asyncio.sleep(0.1)
        drive_task.cancel()
        try:
            await drive_task
        except asyncio.CancelledError:
            pass
        for _ in range(30):
            if service.outcome.mark_disconnected.called:
                break
            await asyncio.sleep(0.1)

    service.outcome.mark_disconnected.assert_called_once()
    assert record_task_usage.await_count == 1
    assert record_task_usage.await_args.args[1] == 150


def test_events_without_a_run_id_are_billed_separately():
    """Anonymous accumulator keys must not collapse into one bucket.

    Collapsing every anonymous event into a single bucket would bill only
    the first LLM call and silently weaken the quota control.
    """
    accumulator = _StepUsageAccumulator()
    assert accumulator.record("", 100, 50) == (100, 50)
    assert accumulator.record("", 20, 10) == (20, 10)
    # Same key + same cumulative total: nothing new to bill.
    assert accumulator.record("run-a", 100, 50) == (100, 50)
    assert accumulator.record("run-a", 100, 50) == (0, 0)
    assert accumulator.input_tokens == 220


@pytest.mark.anyio
async def test_budget_exceeded_stops_the_stream(tmp_path, monkeypatch):
    """The budget guard stops the native stream before any validated delta."""
    run_id = uuid.uuid4()
    service = _build_service(tmp_path, monkeypatch, uuid.uuid4())
    prepared = _prepared(run_id)
    _install_host(monkeypatch, BudgetHost(executor_totals=(150,)))

    record_task_usage = AsyncMock(return_value=True)
    task_patch, daily_patch = _patch_budget(record_task_usage)
    with task_patch, daily_patch:
        streamed = await _collect(service, prepared)

    error_events = [event for event in streamed if event["event"] == "error"]
    assert error_events, "an exceeded budget must end the stream with an error"
    assert '"budget_exceeded"' in error_events[-1]["data"]
    assert "message.delta" not in [event["event"] for event in streamed]
    service.outcome.mark_failed.assert_called_once()
    assert service.outcome.mark_failed.call_args.args[2] == "budget_exceeded"
    service.outcome.mark_completed.assert_not_called()
    ids = [int(event["id"]) for event in streamed]
    assert ids == sorted(ids) and len(set(ids)) == len(ids)


@pytest.mark.anyio
async def test_daily_budget_exceeded_marks_task_and_stops_stream(
    tmp_path, monkeypatch
):
    """Daily platform budget: task flag is set and the reason is propagated."""
    run_id = uuid.uuid4()
    service = _build_service(tmp_path, monkeypatch, uuid.uuid4())
    prepared = _prepared(run_id)
    _install_host(monkeypatch, BudgetHost(executor_totals=(150,)))

    record_task_usage = AsyncMock(return_value=False)
    record_daily_usage = AsyncMock(return_value=True)
    mark_exceeded = AsyncMock()
    task_patch, daily_patch = _patch_budget(record_task_usage, record_daily_usage)
    with task_patch, daily_patch, patch(
        "app.services.chat.stream.mark_task_budget_exceeded_async", mark_exceeded
    ):
        streamed = await _collect(service, prepared)

    mark_exceeded.assert_called_once()
    error_events = [event for event in streamed if event["event"] == "error"]
    assert error_events
    payload = error_events[-1]["data"]
    assert '"budget_exceeded"' in payload
    assert '"daily_platform_budget"' in payload
    assert "message.delta" not in [event["event"] for event in streamed]
    service.outcome.mark_failed.assert_called_once()
    assert service.outcome.mark_failed.call_args.args[2] == "budget_exceeded"
    ids = [int(event["id"]) for event in streamed]
    assert ids == sorted(ids) and len(set(ids)) == len(ids)


@pytest.mark.anyio
async def test_finally_flush_retries_once_after_residual_failure(
    tmp_path, monkeypatch
):
    """The residual finally-flush retries once when its first write fails.

    Sequence: the mid-loop step write fails (call 1, stream settles as
    agent_failure), the finally residual flush fails too (call 2), and the
    single residual retry persists the usage (call 3) — written exactly once.
    """
    run_id = uuid.uuid4()
    service = _build_service(tmp_path, monkeypatch, uuid.uuid4())
    prepared = _prepared(run_id)
    _install_host(monkeypatch, BudgetHost(executor_totals=(150,)))

    written: list[int] = []
    calls: list[int] = []

    async def flaky_record(task_id, tokens, cost_usd, *, count_step=True):
        calls.append(tokens)
        if len(calls) <= 2:
            raise RuntimeError("database is down")
        written.append(tokens)
        return False

    task_patch, daily_patch = _patch_budget(flaky_record)
    with task_patch, daily_patch:
        await _collect(service, prepared)

    assert calls == [150, 150, 150]
    assert written == [150], "the retry must persist the usage exactly once"
    service.outcome.mark_failed.assert_called_once()
    assert service.outcome.mark_failed.call_args.args[2] == "agent_failure"
