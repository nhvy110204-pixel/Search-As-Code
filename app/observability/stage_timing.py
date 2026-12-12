from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from functools import wraps
from typing import Awaitable, Callable, Iterator, ParamSpec, TypeVar

from app.observability.metrics import record_chat_pipeline_stage

logger = logging.getLogger(__name__)

P = ParamSpec("P")
R = TypeVar("R")


def observe_async_stage(stage: str) -> Callable[
    [Callable[P, Awaitable[R]]],
    Callable[P, Awaitable[R]],
]:
    """Observe the duration of an async operation, including failures."""

    def decorate(function: Callable[P, Awaitable[R]]) -> Callable[P, Awaitable[R]]:
        @wraps(function)
        async def wrapped(*args: P.args, **kwargs: P.kwargs) -> R:
            started_at = time.perf_counter()
            result: R | None = None
            try:
                result = await function(*args, **kwargs)
                return result
            finally:
                duration_seconds = time.perf_counter() - started_at
                record_chat_pipeline_stage(stage, duration_seconds)
                run_id = getattr(result, "run_id", None)
                if run_id is not None:
                    logger.info(
                        "Chat pipeline stage timings",
                        extra={
                            "run_id": str(run_id),
                            "execution_mode": "preparation",
                            "stage_timings_ms": {
                                stage: round(duration_seconds * 1000, 2)
                            },
                        },
                    )

        return wrapped

    return decorate


class ChatStageTimings:
    """Collect low-cardinality stage durations and emit one content-free run log."""

    def __init__(self, run_id: str, execution_mode: str) -> None:
        self.run_id = run_id
        self.execution_mode = execution_mode
        self.stage_timings_ms: dict[str, float] = {}

    def set_execution_mode(self, execution_mode: str) -> None:
        self.execution_mode = execution_mode

    def record(self, stage: str, started_at: float) -> float:
        duration_seconds = max(time.perf_counter() - started_at, 0.0)
        duration_ms = duration_seconds * 1000
        self.stage_timings_ms[stage] = round(
            self.stage_timings_ms.get(stage, 0.0) + duration_ms,
            2,
        )
        record_chat_pipeline_stage(stage, duration_seconds)
        return duration_seconds

    @contextmanager
    def measure(self, stage: str) -> Iterator[None]:
        started_at = time.perf_counter()
        try:
            yield
        finally:
            self.record(stage, started_at)

    def log_summary(self) -> None:
        logger.info(
            "Chat pipeline stage timings",
            extra={
                "run_id": self.run_id,
                "execution_mode": self.execution_mode,
                "stage_timings_ms": dict(self.stage_timings_ms),
            },
        )


def observe_chat_stage(stage: str, duration_seconds: float) -> None:
    """Record a measured stage when a per-run timing collector is unavailable."""
    record_chat_pipeline_stage(stage, duration_seconds)
