"""Phase 0.5 contract tests: blocking DB work must not block the event loop.

``run_db_task`` is the seam that keeps the synchronous SQLAlchemy engine off
the FastAPI event loop. These tests lock the three properties the hot path
depends on:

* the event loop keeps running while the worker thread is busy,
* every task gets its own session and that session is closed again,
* a task that exceeds its timeout fails loudly instead of hanging the stream.
"""
from __future__ import annotations

import asyncio
import time
from unittest.mock import MagicMock

import pytest

from app.services.agent.runtime.db import run_db_task


@pytest.mark.anyio
async def test_run_db_task_does_not_block_the_event_loop():
    """A slow DB task must not stop the event loop from making progress."""
    heartbeats = 0
    started = time.perf_counter()

    def slow_task(session, delay_s: float = 0.25) -> str:
        time.sleep(delay_s)
        return "done"

    async def heartbeat() -> None:
        nonlocal heartbeats
        while True:
            await asyncio.sleep(0.01)
            heartbeats += 1

    beat = asyncio.create_task(heartbeat())
    try:
        result = await run_db_task(slow_task, operation="test.slow")
    finally:
        beat.cancel()
        with pytest.raises(asyncio.CancelledError):
            await beat

    elapsed = time.perf_counter() - started

    assert result == "done"
    # The worker thread was busy for ~250ms; the loop must have ticked many
    # times in parallel instead of being blocked for the whole duration.
    assert heartbeats >= 5
    assert elapsed >= 0.25


@pytest.mark.anyio
async def test_run_db_task_opens_and_closes_its_own_session():
    """The session is created inside the task and closed when it is done."""
    session = MagicMock()
    factory = MagicMock(return_value=session)

    def task(db, value: int) -> int:
        assert db is session
        return value * 2

    result = await run_db_task(
        task,
        21,
        operation="test.session",
        session_factory=factory,
    )

    assert result == 42
    factory.assert_called_once()
    session.close.assert_called_once()


@pytest.mark.anyio
async def test_run_db_task_closes_the_session_even_when_the_task_fails():
    session = MagicMock()
    factory = MagicMock(return_value=session)

    def failing_task(db):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        await run_db_task(
            failing_task,
            operation="test.failure",
            session_factory=factory,
        )

    session.close.assert_called_once()


@pytest.mark.anyio
async def test_run_db_task_times_out_instead_of_hanging():
    session = MagicMock()
    factory = MagicMock(return_value=session)

    def slow_task(db):
        time.sleep(0.2)
        return "late"

    with pytest.raises(asyncio.TimeoutError):
        await run_db_task(
            slow_task,
            timeout_s=0.05,
            operation="test.timeout",
            session_factory=factory,
        )

    # The worker thread still finishes and closes its session.
    await asyncio.sleep(0.3)
    session.close.assert_called_once()


@pytest.mark.anyio
async def test_run_db_task_forwards_keyword_arguments():
    def task(db, *, factor: int = 1) -> int:
        return factor

    assert await run_db_task(task, factor=7, operation="test.kwargs") == 7


@pytest.mark.anyio
async def test_run_db_task_uses_the_configured_default_timeout(monkeypatch):
    """The default budget comes from the settings, not from a hardcoded value."""
    from app.config.settings import settings

    session = MagicMock()
    factory = MagicMock(return_value=session)

    def slow_task(db):
        time.sleep(0.2)
        return "late"

    monkeypatch.setattr(settings, "DB_TASK_TIMEOUT_SECONDS", 0.05)

    with pytest.raises(asyncio.TimeoutError):
        await run_db_task(slow_task, operation="test.default_timeout", session_factory=factory)

    await asyncio.sleep(0.3)
    session.close.assert_called_once()


@pytest.mark.anyio
async def test_cancelled_db_task_still_completes_in_the_worker_thread():
    """Cancelling the await must not lose the write that is already running.

    The budget accounting relies on this: a cancelled stream still charges the
    tokens of the step that was in flight.
    """
    session = MagicMock()
    factory = MagicMock(return_value=session)
    completed: list[str] = []

    def slow_task(db):
        time.sleep(0.2)
        completed.append("written")
        return "written"

    task = asyncio.create_task(
        run_db_task(slow_task, operation="test.cancel", session_factory=factory)
    )
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    await asyncio.sleep(0.35)
    assert completed == ["written"]
    session.close.assert_called_once()


@pytest.mark.anyio
async def test_ten_concurrent_db_tasks_do_not_serialize():
    """Ten parallel streams must not pay ten times the DB latency.

    This is the unit-test proxy of the Phase 0.5 load check: with the blocking
    work in a worker thread the total wall time stays close to the latency of
    a single task instead of growing linearly with the number of streams.
    """
    session = MagicMock()
    factory = MagicMock(return_value=session)

    def slow_task(db, delay_s: float = 0.2) -> str:
        time.sleep(delay_s)
        return "done"

    started = time.perf_counter()
    results = await asyncio.gather(
        *(
            run_db_task(
                slow_task,
                operation="test.load",
                session_factory=factory,
            )
            for _ in range(10)
        )
    )
    elapsed = time.perf_counter() - started

    assert results == ["done"] * 10
    # Serial execution would need ~2s; the threads must overlap.
    assert elapsed < 1.0, f"the DB tasks were serialized ({elapsed:.2f}s)"
    assert factory.call_count == 10
