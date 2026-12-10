"""Phase 2 contract tests: CancellationController source fusion."""
from __future__ import annotations

import asyncio

import pytest

from app.services.agent.runtime.cancellation import (
    CancellationController,
    CancellationReason,
    StreamCancelled,
)
from app.services.chat.stream_state import stream_state_manager


async def _never_disconnected() -> bool:
    return False


async def _always_disconnected() -> bool:
    return True


def _controller(**overrides) -> CancellationController:
    values = {
        "run_id": overrides.pop("run_id", _any_uuid()),
        "is_disconnected": _never_disconnected,
        "total_timeout_s": 0,
        "user_cancelled_check": _never_user_cancelled,
    }
    values.update(overrides)
    return CancellationController(**values)


def _any_uuid():
    import uuid

    return uuid.uuid4()


async def _never_user_cancelled(run_id) -> bool:
    return False


@pytest.mark.anyio
async def test_user_cancel_flag_sets_user_cancelled_reason():
    async def check(run_id):
        return True

    controller = _controller(user_cancelled_check=check)
    assert await controller.poll_once() is True
    assert controller.is_cancelled is True
    assert controller.reason == CancellationReason.USER_CANCELLED


@pytest.mark.anyio
async def test_disconnect_callable_sets_client_disconnected_reason():
    controller = _controller(is_disconnected=_always_disconnected)
    assert await controller.poll_once() is True
    assert controller.reason == CancellationReason.CLIENT_DISCONNECTED


@pytest.mark.anyio
async def test_total_timeout_sets_timeout_reason():
    controller = _controller(total_timeout_s=0.05)
    await asyncio.sleep(0.06)
    assert await controller.poll_once() is True
    assert controller.reason == CancellationReason.TOTAL_TIMEOUT


@pytest.mark.anyio
async def test_background_watcher_cancels_without_polling_by_hand():
    flag = {"value": False}

    async def check(run_id):
        return flag["value"]

    controller = _controller(user_cancelled_check=check, poll_interval_s=0.01)
    await controller.start()
    try:
        flag["value"] = True
        reason = await asyncio.wait_for(controller.wait(), timeout=2.0)
        assert reason == CancellationReason.USER_CANCELLED
        assert controller.is_cancelled is True
    finally:
        await controller.aclose()


@pytest.mark.anyio
async def test_deadline_watcher_enforces_total_timeout():
    controller = _controller(total_timeout_s=0.05, poll_interval_s=0.01)
    await controller.start()
    try:
        reason = await asyncio.wait_for(controller.wait(), timeout=2.0)
        assert reason == CancellationReason.TOTAL_TIMEOUT
    finally:
        await controller.aclose()


def test_cancel_is_idempotent_and_reason_priority_wins():
    controller = _controller()
    assert controller.cancel(CancellationReason.CLIENT_DISCONNECTED) is True
    # Lower/equal priority does not replace the reason.
    assert controller.cancel(CancellationReason.TOTAL_TIMEOUT) is False
    assert controller.reason == CancellationReason.CLIENT_DISCONNECTED
    # Higher priority replaces it.
    assert controller.cancel(CancellationReason.BUDGET_EXCEEDED) is True
    assert controller.reason == CancellationReason.BUDGET_EXCEEDED
    # Same reason again: no-op.
    assert controller.cancel(CancellationReason.BUDGET_EXCEEDED) is False
    assert controller.is_cancelled is True


def test_cancel_accepts_plain_strings():
    controller = _controller()
    assert controller.cancel("user_cancelled") is True
    assert controller.reason == CancellationReason.USER_CANCELLED


def test_throw_if_cancelled_raises_with_reason():
    controller = _controller()
    controller.throw_if_cancelled()  # no-op before cancel
    controller.cancel(CancellationReason.USER_CANCELLED)
    with pytest.raises(StreamCancelled) as excinfo:
        controller.throw_if_cancelled()
    assert excinfo.value.reason == CancellationReason.USER_CANCELLED


@pytest.mark.anyio
async def test_wait_returns_immediately_when_already_cancelled():
    controller = _controller()
    controller.cancel(CancellationReason.BUDGET_EXCEEDED)
    reason = await asyncio.wait_for(controller.wait(), timeout=1.0)
    assert reason == CancellationReason.BUDGET_EXCEEDED


@pytest.mark.anyio
async def test_aclose_is_idempotent_and_stops_watchers():
    controller = _controller(poll_interval_s=0.01)
    await controller.start()
    await controller.aclose()
    await controller.aclose()
    assert controller._watcher_tasks == []


@pytest.mark.anyio
async def test_poll_once_swallows_source_exceptions():
    """A failing Redis/disconnect probe must not crash the watcher loop."""

    async def broken_check(run_id):
        raise RuntimeError("redis down")

    async def broken_disconnect():
        raise RuntimeError("asgi gone")

    controller = _controller(
        user_cancelled_check=broken_check,
        is_disconnected=broken_disconnect,
    )
    assert await controller.poll_once() is False
    assert controller.is_cancelled is False


@pytest.mark.anyio
async def test_default_user_check_uses_stream_state_manager(monkeypatch):
    """Without injection, the Redis flag via stream_state_manager is used."""
    calls = {"n": 0}

    async def fake_is_cancelled_async(run_id):
        calls["n"] += 1
        return True

    monkeypatch.setattr(
        stream_state_manager, "is_cancelled_async", fake_is_cancelled_async
    )
    controller = CancellationController(
        run_id=_any_uuid(),
        is_disconnected=_never_disconnected,
        total_timeout_s=0,
    )
    assert await controller.poll_once() is True
    assert controller.reason == CancellationReason.USER_CANCELLED
    assert calls["n"] == 1
