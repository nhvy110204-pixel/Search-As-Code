"""TelemetryRecorder — unified Trace/Span recording (Phase 2b).

Stable interface for Phase 3's native loop:

* ``start_trace`` / ``record_span`` / ``finish_trace`` — async, DB-backed via
  ``run_db_task`` (own session in a worker thread, plain dicts across the
  thread boundary, never blocks the event loop);
* ``schedule_*`` fire-and-forget variants for hot paths (kept alive by a
  module-level pending-task set, failures logged + metered, never raised);
* ``record_timing_spans`` — converts ``ChatStageTimings`` stage durations
  into spans and mirrors them to OpenTelemetry (``trace_task_span``);
* Langfuse export through an **explicit** client (no ``os.environ``
  mutation) with ``redact_sensitive_data`` + snippet truncation applied to
  every payload before it leaves the process.

In the test environment DB persistence is disabled by default (tests that
exercise persistence inject a session factory + ``enabled=True``).
"""
from __future__ import annotations

import asyncio
import logging
import os
import sys
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any

from langfuse import Langfuse

from app.config.settings import settings
from app.core.database import SessionLocal
from app.core.langfuse_tracing import _emit_langfuse_span
from app.core.llm.types import redact_secrets
from app.core.logger import service_boundary
from app.guardrails.redactor import redact_sensitive_data, truncate_source_snippets
from app.models.span import Span
from app.models.trace import Trace
from app.observability.metrics import SAC_TELEMETRY_ERRORS_TOTAL
from app.observability.tracing import trace_task_span
from app.services.agent.runtime.db import run_db_task

logger = logging.getLogger(__name__)

# Fire-and-forget telemetry tasks keep a strong reference until done.
_PENDING_TELEMETRY_TASKS: set[asyncio.Task] = set()


def _sanitize(value: Any) -> Any:
    """Redact secrets and truncate long strings in telemetry payloads."""

    def _walk(item: Any) -> Any:
        if isinstance(item, str):
            return truncate_source_snippets(
                redact_secrets(item), settings.TRACE_SOURCE_SNIPPET_MAX_CHARS
            )
        if isinstance(item, dict):
            return {key: _walk(val) for key, val in item.items()}
        if isinstance(item, (list, tuple)):
            return [_walk(element) for element in item]
        return item

    # redact_sensitive_data handles well-known secret fields/patterns first,
    # then the recursive walk catches key-shaped strings anywhere else.
    return _walk(redact_sensitive_data(value))


@dataclass
class SpanRecord:
    name: str
    span_type: str = "agent"
    model: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    status: str = "success"
    input: Any = None
    output: Any = None
    parent_span_id: uuid.UUID | None = None
    started_at: datetime | None = None
    ended_at: datetime | None = None
    duration_ms: int = 0


def _insert_trace(session, trace: dict[str, Any]) -> str:
    row = Trace(
        id=uuid.UUID(trace["id"]),
        user_id=uuid.UUID(str(trace["user_id"])),
        session_id=uuid.UUID(trace["session_id"]) if trace.get("session_id") else None,
        task_id=uuid.UUID(trace["task_id"]) if trace.get("task_id") else None,
        name=trace["name"],
        input=_sanitize(trace.get("input")),
        output=_sanitize(trace.get("output")),
        trace_metadata=_sanitize(trace.get("metadata") or {}),
        tags=list(trace.get("tags") or []),
    )
    session.add(row)
    session.commit()
    return str(row.id)


def _insert_span(session, span: dict[str, Any]) -> str:
    row = Span(
        trace_id=uuid.UUID(span["trace_id"]),
        parent_span_id=(
            uuid.UUID(span["parent_span_id"]) if span.get("parent_span_id") else None
        ),
        name=span["name"],
        type=span["span_type"],
        model=span.get("model"),
        prompt_tokens=int(span.get("prompt_tokens") or 0),
        completion_tokens=int(span.get("completion_tokens") or 0),
        total_tokens=int(span.get("prompt_tokens") or 0)
        + int(span.get("completion_tokens") or 0),
        cost_usd=Decimal(str(span.get("cost_usd") or 0)),
        started_at=span.get("started_at") or datetime.now(timezone.utc),
        ended_at=span.get("ended_at"),
        duration_ms=int(span.get("duration_ms") or 0),
        status=span.get("status") or "success",
        input=_sanitize(span.get("input")),
        output=_sanitize(span.get("output")),
    )
    session.add(row)
    session.commit()
    return str(row.id)


def _finish_trace(session, trace_id: str, output: Any, status: str) -> None:
    row = session.get(Trace, uuid.UUID(trace_id))
    if row is None:
        return
    row.output = _sanitize(output)
    metadata = dict(row.trace_metadata or {})
    metadata["status"] = status
    metadata["finished_at"] = datetime.now(timezone.utc).isoformat()
    row.trace_metadata = metadata
    session.commit()


class TelemetryRecorder:
    """Async Trace/Span recorder (DB + Langfuse + OTel mirror)."""

    def __init__(
        self,
        *,
        session_factory=None,
        enabled: bool | None = None,
        langfuse_client=None,
    ) -> None:
        self._session_factory = session_factory or SessionLocal
        if enabled is None:
            enabled = not (
                "pytest" in sys.modules
                or settings.APP_ENV == "test"
                or os.environ.get("APP_ENV") == "test"
            )
        self._enabled = enabled
        self._langfuse_client = langfuse_client
        self._langfuse_resolved = langfuse_client is not None

    @property
    def enabled(self) -> bool:
        return self._enabled

    # -- Langfuse (explicit client, no environment mutation) ------------------
    def _client(self):
        if self._langfuse_resolved:
            return self._langfuse_client
        self._langfuse_resolved = True
        if not settings.LANGFUSE_ENABLED:
            return None
        if not settings.LANGFUSE_PUBLIC_KEY or not settings.LANGFUSE_SECRET_KEY:
            return None
        try:
            self._langfuse_client = Langfuse(
                public_key=settings.LANGFUSE_PUBLIC_KEY,
                secret_key=settings.LANGFUSE_SECRET_KEY,
                host=settings.LANGFUSE_HOST,
            )
        except Exception:
            logger.debug("Langfuse client unavailable for telemetry", exc_info=True)
            self._langfuse_client = None
        return self._langfuse_client

    def _push_span_to_langfuse(self, span: dict[str, Any]) -> None:
        client = self._client()
        if client is None:
            return
        try:
            _emit_langfuse_span(
                client,
                trace_id=str(span["trace_id"]),
                name=f"agent.{span['name']}",
                start_time=span.get("started_at") or datetime.now(timezone.utc),
                end_time=span.get("ended_at"),
                input=_sanitize(span.get("input")),
                output=_sanitize(span.get("output")),
                metadata={
                    "type": span.get("span_type"),
                    "status": span.get("status"),
                    "duration_ms": span.get("duration_ms"),
                },
            )
            client.flush()
        except Exception:
            logger.debug("Langfuse telemetry span push failed", exc_info=True)
            SAC_TELEMETRY_ERRORS_TOTAL.labels(operation="telemetry_langfuse").inc()

    # -- DB-backed API ---------------------------------------------------------
    @service_boundary("Telemetry Start Trace")
    async def start_trace(
        self,
        *,
        user_id: uuid.UUID,
        name: str = "sac_run",
        trace_id: uuid.UUID | None = None,
        session_id: uuid.UUID | None = None,
        task_id: uuid.UUID | None = None,
        input: Any = None,
        metadata: dict[str, Any] | None = None,
        tags: list[str] | None = None,
    ) -> uuid.UUID:
        resolved_id = trace_id or uuid.uuid4()
        if not self._enabled:
            return resolved_id
        trace = {
            "id": str(resolved_id),
            "user_id": str(user_id),
            "session_id": str(session_id) if session_id else None,
            "task_id": str(task_id) if task_id else None,
            "name": name,
            "input": input,
            "output": None,
            "metadata": metadata or {},
            "tags": tags or [],
        }
        await run_db_task(
            _insert_trace,
            trace,
            operation="telemetry.start_trace",
            session_factory=self._session_factory,
        )
        return resolved_id

    @service_boundary("Telemetry Record Span")
    async def record_span(self, trace_id: uuid.UUID, span: SpanRecord) -> None:
        payload = {
            "trace_id": str(trace_id),
            "parent_span_id": str(span.parent_span_id) if span.parent_span_id else None,
            "name": span.name,
            "span_type": span.span_type,
            "model": span.model,
            "prompt_tokens": span.prompt_tokens,
            "completion_tokens": span.completion_tokens,
            "cost_usd": span.cost_usd,
            "status": span.status,
            "input": span.input,
            "output": span.output,
            "started_at": span.started_at,
            "ended_at": span.ended_at,
            "duration_ms": span.duration_ms,
        }
        if self._enabled:
            await run_db_task(
                _insert_span,
                payload,
                operation="telemetry.record_span",
                session_factory=self._session_factory,
            )
        # Langfuse export always runs off the event loop.
        await asyncio.to_thread(self._push_span_to_langfuse, payload)

    @service_boundary("Telemetry Finish Trace")
    async def finish_trace(
        self, trace_id: uuid.UUID, *, output: Any = None, status: str = "success"
    ) -> None:
        if not self._enabled:
            return
        await run_db_task(
            _finish_trace,
            str(trace_id),
            output,
            status,
            operation="telemetry.finish_trace",
            session_factory=self._session_factory,
        )

    @asynccontextmanager
    async def trace_span(
        self,
        trace_id: uuid.UUID,
        name: str,
        *,
        span_type: str = "agent",
        model: str | None = None,
        parent_span_id: uuid.UUID | None = None,
        input: Any = None,
    ) -> AsyncIterator[SpanRecord]:
        """Record one span around a block; mirrors to OTel when enabled."""
        span = SpanRecord(
            name=name,
            span_type=span_type,
            model=model,
            input=input,
            parent_span_id=parent_span_id,
            started_at=datetime.now(timezone.utc),
        )
        started = time.perf_counter()
        status = "success"
        try:
            async with trace_task_span(str(trace_id), name):
                yield span
        except BaseException:
            status = "error"
            raise
        finally:
            span.status = status
            span.ended_at = datetime.now(timezone.utc)
            span.duration_ms = int((time.perf_counter() - started) * 1000)
            self.schedule_span(trace_id, span)

    async def record_timing_spans(
        self, trace_id: uuid.UUID, stage_timings_ms: dict[str, float]
    ) -> None:
        """Turn ChatStageTimings durations into spans (single hook point)."""
        now = datetime.now(timezone.utc)
        for stage, duration_ms in (stage_timings_ms or {}).items():
            span = SpanRecord(
                name=stage,
                span_type="agent",
                duration_ms=int(duration_ms),
                started_at=now,
                ended_at=now,
                output={"duration_ms": duration_ms},
            )
            await self.record_span(trace_id, span)

    # -- fire-and-forget scheduling (hot paths) ---------------------------------
    def _schedule(self, coro) -> None:
        try:
            task = asyncio.ensure_future(coro)
        except RuntimeError:
            # No running loop (sync caller): run the DB write in a thread is
            # not possible for coroutines; telemetry is best-effort here.
            coro.close()
            return
        _PENDING_TELEMETRY_TASKS.add(task)

        def _done(done_task: asyncio.Task) -> None:
            _PENDING_TELEMETRY_TASKS.discard(done_task)
            if done_task.cancelled():
                return
            exc = done_task.exception()
            if exc is not None:
                logger.debug("Telemetry write failed: %s", exc, exc_info=True)
                SAC_TELEMETRY_ERRORS_TOTAL.labels(operation="telemetry_write").inc()

        task.add_done_callback(_done)

    def schedule_start_trace(self, **kwargs) -> uuid.UUID:
        trace_id = kwargs.get("trace_id") or uuid.uuid4()
        kwargs["trace_id"] = trace_id
        self._schedule(self.start_trace(**kwargs))
        return trace_id

    def schedule_span(self, trace_id: uuid.UUID, span: SpanRecord) -> None:
        self._schedule(self.record_span(trace_id, span))

    def schedule_timing_spans(
        self, trace_id: uuid.UUID, stage_timings_ms: dict[str, float]
    ) -> None:
        self._schedule(self.record_timing_spans(trace_id, stage_timings_ms))

    def schedule_finish_trace(
        self, trace_id: uuid.UUID, *, output: Any = None, status: str = "success"
    ) -> None:
        self._schedule(
            self.finish_trace(trace_id, output=output, status=status)
        )


_default_recorder: TelemetryRecorder | None = None


def get_telemetry_recorder() -> TelemetryRecorder:
    global _default_recorder
    if _default_recorder is None:
        _default_recorder = TelemetryRecorder()
    return _default_recorder


async def close_telemetry_recorder() -> None:
    """Wait briefly for pending fire-and-forget writes on shutdown."""
    if not _PENDING_TELEMETRY_TASKS:
        return
    try:
        await asyncio.wait_for(
            asyncio.gather(*list(_PENDING_TELEMETRY_TASKS), return_exceptions=True),
            timeout=5.0,
        )
    except asyncio.TimeoutError:
        logger.warning(
            "Telemetry recorder shutdown timed out with %s writes pending",
            len(_PENDING_TELEMETRY_TASKS),
        )


__all__ = [
    "SpanRecord",
    "TelemetryRecorder",
    "close_telemetry_recorder",
    "get_telemetry_recorder",
]
