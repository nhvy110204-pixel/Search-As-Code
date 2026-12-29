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
    pass


_DEFAULT_TIMEOUT = _DefaultTimeout()


SLOW_DB_TASK_SECONDS = 1.0


def _call_with_session(
    fn: Callable[..., T],
    session: Session,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> T:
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
