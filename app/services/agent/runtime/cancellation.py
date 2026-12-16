"""Unified cooperative cancellation for one chat stream (Phase 2).

``CancellationController`` folds every cancellation source of a stream into
a single ``asyncio.Event`` plus a ``cancel_reason``:

* the ASGI ``is_disconnected()`` callable of the SSE response,
* the distributed user-cancel flag (``RedisStreamStateManager``),
* the total stream deadline (``CHAT_STREAM_TOTAL_TIMEOUT_SECONDS``),
* budget exhaustion (signalled by the stream loop, Phase 0.5 accounting).

The total deadline is a *run* deadline, not a wall-clock one: while a turn
is paused waiting for the user (plan review / ``ask.user``, Lát J) the run
is not hanging, it is waiting for a human. ``pause_deadline()`` freezes
the remaining budget for exactly that window, so a user who thinks for
five minutes does not get their turn killed by a provider deadline. Every
other source (user stop, client disconnect, budget) still fires during a
pause.

Rules:
* ``cancel()`` is idempotent; when several sources fire, the surviving
  reason is the highest-priority one
  (``budget_exceeded`` > ``user_cancelled`` > ``client_disconnected`` >
  ``total_timeout``);
* ``wait()`` never blocks the event loop — the Redis flag is polled with
  ``is_cancelled_async`` (worker thread) by a background watcher task;
* ``throw_if_cancelled()`` raises :class:`StreamCancelled` carrying the
  reason so the stream loop can settle exactly once.
"""
from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from enum import StrEnum

from app.config.settings import settings
from app.services.agent.runtime.stream_state import stream_state_manager

logger = logging.getLogger(__name__)


class CancellationReason(StrEnum):
    USER_CANCELLED = "user_cancelled"
    CLIENT_DISCONNECTED = "client_disconnected"
    TOTAL_TIMEOUT = "total_timeout"
    BUDGET_EXCEEDED = "budget_exceeded"


# Higher number wins when several sources fire for the same stream. Budget
# settlement must not be masked by a disconnect racing it, and an explicit
# user stop outranks a passive disconnect.
_REASON_PRIORITY: dict[CancellationReason, int] = {
    CancellationReason.BUDGET_EXCEEDED: 40,
    CancellationReason.USER_CANCELLED: 30,
    CancellationReason.CLIENT_DISCONNECTED: 20,
    CancellationReason.TOTAL_TIMEOUT: 10,
}


class StreamCancelled(RuntimeError):
    """Raised by ``throw_if_cancelled``; carries the winning reason."""

    def __init__(self, reason: CancellationReason) -> None:
        self.reason = reason
        super().__init__(f"stream cancelled: {reason.value}")


class CancellationController:
    """One cancellation event per stream, fed by every source (Phase 2).

    No ``@service_boundary`` here on purpose: this is a high-frequency
    internal runtime primitive (polling), and the owning service boundary is
    ``ChatStreamService.stream_events`` which logs the operation once.
    """

    def __init__(
        self,
        *,
        run_id: uuid.UUID,
        is_disconnected: Callable[[], Awaitable[bool]] | None = None,
        total_timeout_s: float | None = None,
        poll_interval_s: float = 0.25,
        user_cancelled_check: Callable[[uuid.UUID], Awaitable[bool]] | None = None,
    ) -> None:
        self.run_id = run_id
        self._is_disconnected = is_disconnected
        self._total_timeout_s = (
            float(settings.CHAT_STREAM_TOTAL_TIMEOUT_SECONDS)
            if total_timeout_s is None
            else float(total_timeout_s)
        )
        self._poll_interval_s = max(0.01, float(poll_interval_s))
        self._user_cancelled_check = (
            user_cancelled_check or stream_state_manager.is_cancelled_async
        )
        self._event = asyncio.Event()
        self._reason: CancellationReason | None = None
        self._started_at = time.perf_counter()
        # Deadline clock: separate from ``_started_at`` (which feeds
        # ``elapsed_s``) so pausing it never rewinds reported elapsed time.
        self._deadline_started_at = self._started_at
        self._deadline_paused = False
        self._deadline_budget_s = self._total_timeout_s
        self._watcher_tasks: list[asyncio.Task] = []
        self._started = False

    # -- state ---------------------------------------------------------------
    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()

    @property
    def reason(self) -> CancellationReason | None:
        return self._reason

    @property
    def elapsed_s(self) -> float:
        return time.perf_counter() - self._started_at

    # -- total-deadline pause (Lát J) ----------------------------------------
    @property
    def deadline_paused(self) -> bool:
        return self._deadline_paused

    def pause_deadline(self) -> None:
        """Freeze the total deadline while the turn waits for the user.

        Idempotent: nested pauses (a question inside a plan review) keep
        the *first* frozen budget, so the wait window cannot be extended
        by pausing twice.
        """
        if self._deadline_paused or self._total_timeout_s <= 0:
            return
        self._deadline_budget_s = max(0.0, self._deadline_budget())
        self._deadline_paused = True
        logger.info(
            "Total deadline paused while waiting for the user run_id=%s "
            "elapsed_s=%.1f remaining_s=%.1f",
            self.run_id,
            self.elapsed_s,
            self._deadline_budget_s,
        )

    def resume_deadline(self) -> None:
        """Resume the total deadline with the budget left before the pause."""
        if not self._deadline_paused:
            return
        remaining = self._deadline_budget_s
        self._deadline_paused = False
        self._deadline_started_at = time.perf_counter()
        # The frozen budget becomes the new total from here on.
        self._total_timeout_s = remaining
        self._deadline_budget_s = remaining
        logger.info(
            "Total deadline resumed run_id=%s remaining_s=%.1f",
            self.run_id,
            remaining,
        )

    def _deadline_budget(self) -> float:
        """Remaining total-deadline budget in seconds (0 = expired)."""
        if self._deadline_paused:
            return self._deadline_budget_s
        return self._total_timeout_s - (
            time.perf_counter() - self._deadline_started_at
        )

    def cancel(self, reason: CancellationReason | str) -> bool:
        """Signal cancellation. Idempotent; returns True if newly cancelled.

        When a reason is already recorded, a higher-priority reason replaces
        it (the event stays set either way).
        """
        incoming = (
            reason
            if isinstance(reason, CancellationReason)
            else CancellationReason(str(reason))
        )
        if self._reason is not None and (
            _REASON_PRIORITY[incoming] <= _REASON_PRIORITY[self._reason]
        ):
            return False
        first = self._reason is None
        self._reason = incoming
        self._event.set()
        if first:
            logger.info(
                "Cancellation requested run_id=%s reason=%s",
                self.run_id,
                incoming.value,
            )
        else:
            logger.info(
                "Cancellation reason upgraded run_id=%s reason=%s",
                self.run_id,
                incoming.value,
            )
        # True when the recorded reason changed (first cancel or upgrade).
        return True

    def throw_if_cancelled(self) -> None:
        if self._reason is not None:
            raise StreamCancelled(self._reason)

    async def wait(self) -> CancellationReason:
        """Wait until any source cancels the stream; return the reason."""
        await self._event.wait()
        assert self._reason is not None
        return self._reason

    # -- source polling --------------------------------------------------------
    async def poll_once(self) -> bool:
        """Check the external sources once. Returns True if now cancelled."""
        if self._event.is_set():
            return True
        # Total deadline first: cheap and deterministic. While the turn is
        # paused for the user the budget is frozen, so this no-ops.
        if self._total_timeout_s > 0 and self._deadline_budget() <= 0:
            self.cancel(CancellationReason.TOTAL_TIMEOUT)
            return True
        try:
            if await self._user_cancelled_check(self.run_id):
                self.cancel(CancellationReason.USER_CANCELLED)
                return True
        except Exception:
            logger.debug(
                "User-cancel check failed run_id=%s", self.run_id, exc_info=True
            )
        if self._is_disconnected is not None:
            try:
                if await self._is_disconnected():
                    self.cancel(CancellationReason.CLIENT_DISCONNECTED)
                    return True
            except Exception:
                logger.debug(
                    "is_disconnected check failed run_id=%s",
                    self.run_id,
                    exc_info=True,
                )
        return self._event.is_set()

    async def _watch_sources(self) -> None:
        while not self._event.is_set():
            if await self.poll_once():
                return
            try:
                await asyncio.wait_for(
                    self._event.wait(), timeout=self._poll_interval_s
                )
            except asyncio.TimeoutError:
                continue

    async def _watch_deadline(self) -> None:
        if self._total_timeout_s <= 0:
            return
        while not self._event.is_set():
            budget = self._deadline_budget()
            if budget <= 0:
                self.cancel(CancellationReason.TOTAL_TIMEOUT)
                return
            try:
                await asyncio.wait_for(
                    self._event.wait(),
                    timeout=min(budget, max(self._poll_interval_s, 0.25)),
                )
                return
            except asyncio.TimeoutError:
                # Paused or still running: re-read the (possibly frozen)
                # budget instead of firing on a stale deadline.
                continue

    # -- lifecycle -------------------------------------------------------------
    async def start(self) -> "CancellationController":
        """Start the background watchers (idempotent)."""
        if self._started:
            return self
        self._started = True
        self._started_at = time.perf_counter()
        self._watcher_tasks.append(asyncio.create_task(self._watch_sources()))
        self._watcher_tasks.append(asyncio.create_task(self._watch_deadline()))
        return self

    async def aclose(self) -> None:
        """Stop the watcher tasks. Safe to call during cancellation."""
        tasks, self._watcher_tasks = self._watcher_tasks, []
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def __aenter__(self) -> "CancellationController":
        await self.start()
        return self

    async def __aexit__(self, *exc_info) -> None:
        await self.aclose()


__all__ = [
    "CancellationController",
    "CancellationReason",
    "StreamCancelled",
]
