"""Run blocking database work without blocking the event loop.

The hot path still uses the synchronous SQLAlchemy engine. Phase 0.5 moves the
blocking units of work (task usage accounting, evidence lookups, telemetry
writes, ...) into a worker thread so the FastAPI event loop keeps serving
other streams while a database round trip is in flight.

Rules enforced by this helper:

* every task opens its **own** session inside the worker thread and closes it
  in a ``finally`` block - a request scoped session is never shared with a
  thread (that would race and leak detached ORM instances);
* only plain data (ids, dicts, DTOs, primitives) crosses the thread boundary -
  sessions and ORM objects never do;
* a task that exceeds ``timeout_s`` raises :class:`asyncio.TimeoutError` and is
  counted in ``db_task_errors_total``;
* the wait time of the caller is recorded in ``db_task_wait_seconds``.

Migration seam: when the engine is migrated to ``AsyncSession`` only the body
of :func:`run_db_task` has to change (create an ``AsyncSession`` and await the
callable). The call sites keep the exact same ``await run_db_task(...)`` shape
and keep passing/returning plain data.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Callable, TypeVar

from sqlalchemy.orm import Session

from app.config.settings import settings
from app.core.database import SessionLocal
from app.observability.metrics import DB_TASK_ERRORS_TOTAL, DB_TASK_WAIT_SECONDS

logger = logging.getLogger(__name__)

T = TypeVar("T")


class _DefaultTimeout:
    """Marker type: use ``settings.DB_TASK_TIMEOUT_SECONDS`` as the budget."""


#: Sentinel for "use the configured default timeout" (``None`` keeps its
#: meaning of "no timeout").
_DEFAULT_TIMEOUT = _DefaultTimeout()

#: Tasks slower than this are logged as slow so regressions are visible.
SLOW_DB_TASK_SECONDS = 1.0


def _call_with_session(
    fn: Callable[..., T],
    session: Session,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> T:
    """Invoke ``fn(session, *args, **kwargs)`` and always close the session."""
    try:
        return fn(session, *args, **kwargs)
    finally:
        session.close()


async def run_db_task(
    fn: Callable[..., T],
    *args: Any,
    timeout_s: float | None | _DefaultTimeout = _DEFAULT_TIMEOUT,
    operation: str = "db",
    session_factory: Callable[[], Session] | None = None,
    **kwargs: Any,
) -> T:
    """Run ``fn(session, *args, **kwargs)`` in a worker thread.

    Args:
        fn: Blocking callable. It receives the dedicated session as its first
            positional argument followed by ``*args``/``**kwargs``.
        *args: Plain data forwarded to ``fn``.
        timeout_s: Wall-clock budget. When it is not given the configured
            ``settings.DB_TASK_TIMEOUT_SECONDS`` is used; ``None`` disables
            the timeout entirely.
        operation: Label used for the metrics and the slow/error logs.
        session_factory: Optional factory for the session. Defaults to
            :data:`app.core.database.SessionLocal`. It is *not* forwarded to
            ``fn``.
        **kwargs: Plain data forwarded to ``fn``.

    Returns:
        Whatever ``fn`` returns - it must be plain data.

    Raises:
        asyncio.TimeoutError: The task exceeded ``timeout_s``.
    """
    factory = session_factory or SessionLocal
    started = time.perf_counter()
    effective_timeout: float | None = (
        settings.DB_TASK_TIMEOUT_SECONDS
        if isinstance(timeout_s, _DefaultTimeout)
        else timeout_s
    )

    def _task() -> T:
        session = factory()
        return _call_with_session(fn, session, args, kwargs)

    try:
        if effective_timeout is None:
            return await asyncio.to_thread(_task)
        return await asyncio.wait_for(asyncio.to_thread(_task), timeout=effective_timeout)
    except asyncio.TimeoutError:
        DB_TASK_ERRORS_TOTAL.labels(operation=operation, error_type="timeout").inc()
        logger.warning(
            "DB task timed out operation=%s timeout_s=%s", operation, effective_timeout
        )
        raise
    except Exception as exc:
        DB_TASK_ERRORS_TOTAL.labels(
            operation=operation, error_type=type(exc).__name__
        ).inc()
        logger.warning(
            "DB task failed operation=%s error=%s",
            operation,
            type(exc).__name__,
            exc_info=True,
        )
        raise
    finally:
        elapsed = time.perf_counter() - started
        DB_TASK_WAIT_SECONDS.labels(operation=operation).observe(elapsed)
        if elapsed >= SLOW_DB_TASK_SECONDS:
            logger.warning(
                "Slow DB task operation=%s elapsed_s=%.3f", operation, elapsed
            )


__all__ = [
    "SLOW_DB_TASK_SECONDS",
    "run_db_task",
]
