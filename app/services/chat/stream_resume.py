"""Durable journal, attachment consumer, heartbeat, and stale-run reclaim helpers."""
from __future__ import annotations

import asyncio
import logging
import sys
import time
import uuid
from collections.abc import AsyncIterator, Callable
from datetime import datetime, timedelta, timezone
from typing import Any

from app.config.settings import settings
from app.core.llm.usage_tracking import TokenUsageCollector, token_usage_scope
from app.core.unit_of_work import UnitOfWork
from app.schemas.dto.chat import PreparedChatStream
from app.services.chat.stream_registry import (
    StreamAttachment,
    get_stream_registry,
    never_disconnected,
)
from app.services.llm.usage_ledger import persist_usage_records

logger = logging.getLogger(__name__)


def _stream_uow_cls():
    facade = sys.modules.get("app.services.chat.stream")
    return getattr(facade, "UnitOfWork", UnitOfWork) if facade else UnitOfWork


async def pump_events(
    service: Any,
    attachment: StreamAttachment,
    prepared: PreparedChatStream,
    stream_inner: Callable[..., AsyncIterator[dict[str, str]]],
) -> None:
    pending: list[dict[str, str]] = []
    last_flush = time.monotonic()

    async def flush_pending() -> None:
        nonlocal pending, last_flush
        if not pending:
            return
        batch, pending = pending, []
        last_flush = time.monotonic()
        await asyncio.shield(
            asyncio.to_thread(
                service._persist_stream_events, attachment.run_id, batch
            )
        )

    heartbeat_task = asyncio.create_task(service._heartbeat_run(attachment.run_id))
    _collector = TokenUsageCollector()
    _scope_cm = token_usage_scope(_collector)
    _scope_cm.__enter__()
    try:
        async for event in stream_inner(prepared, never_disconnected):
            if attachment.base_id is None:
                try:
                    attachment.base_id = int(event.get("id") or 1)
                except (TypeError, ValueError):
                    attachment.base_id = 1
            attachment.events.append(event)
            if len(attachment.events) > 5000:
                trim = len(attachment.events) - 4000
                del attachment.events[:trim]
                if attachment.base_id is not None:
                    attachment.base_id += trim
            attachment.updated.set()
            pending.append(event)
            if len(pending) >= 20 or time.monotonic() - last_flush >= 0.25:
                await flush_pending()
    except BaseException as pump_error:
        if not isinstance(pump_error, asyncio.CancelledError):
            logger.exception(
                "Chat stream producer failed run_id=%s", attachment.run_id
            )
    finally:
        try:
            await asyncio.shield(
                persist_usage_records(
                    [dict(vars(record)) for record in _collector.records],
                    run_id=prepared.run_id,
                    session_id=prepared.session_id,
                    user_id=prepared.user_id,
                    project_id=prepared.project_id,
                )
            )
        finally:
            _scope_cm.__exit__(None, None, None)
        heartbeat_task.cancel()
        try:
            await flush_pending()
        except asyncio.CancelledError:
            pass
        attachment.finished.set()
        attachment.updated.set()
        if attachment.watchdog_task is not None and not attachment.watchdog_task.done():
            attachment.watchdog_task.cancel()
        get_stream_registry().remove(attachment.run_id, attachment)


async def watch_attachment_grace(attachment: StreamAttachment) -> None:
    """Cancel a detached producer nobody resumed within the grace window."""
    grace = float(settings.CHAT_STREAM_DISCONNECT_GRACE_SECONDS)
    if grace <= 0:
        grace = 120.0
    try:
        while not attachment.finished.is_set():
            await asyncio.sleep(1.0)
            if attachment.consumers > 0:
                continue
            if time.monotonic() - attachment.last_active_at > grace:
                logger.info(
                    "Detached chat stream grace expired; cancelling producer run_id=%s",
                    attachment.run_id,
                )
                if attachment.producer_task is not None and not attachment.producer_task.done():
                    attachment.producer_task.cancel()
                return
    except asyncio.CancelledError:
        return


async def consume_attachment(
    attachment: StreamAttachment, after_event_id: int
) -> AsyncIterator[dict[str, str]]:
    """Yield buffered events with id > cursor, then live events by cursor."""
    attachment.consumers += 1
    attachment.last_active_at = time.monotonic()
    cursor = after_event_id or 0
    try:
        while True:
            yielded_any = False
            for event in list(attachment.events):
                try:
                    event_id = int(event.get("id") or 0)
                except (TypeError, ValueError):
                    event_id = 0
                if event_id <= cursor:
                    continue
                cursor = event_id
                yielded_any = True
                attachment.last_active_at = time.monotonic()
                yield event
            if attachment.finished.is_set() and not yielded_any:
                return
            if attachment.finished.is_set():
                continue
            attachment.updated.clear()
            if attachment.events:
                try:
                    last_id = int(attachment.events[-1].get("id") or 0)
                except (TypeError, ValueError):
                    last_id = cursor
                if last_id > cursor:
                    continue
            if attachment.finished.is_set():
                continue
            try:
                await asyncio.wait_for(attachment.updated.wait(), timeout=1.0)
            except asyncio.TimeoutError:
                pass
    finally:
        attachment.consumers -= 1
        attachment.last_active_at = time.monotonic()


def persist_stream_events(
    session_factory: Any, run_id: str, events: list[dict[str, str]]
) -> None:
    """Journal pumped events durably (best-effort)."""
    if not events:
        return
    uow_cls = _stream_uow_cls()
    session = session_factory()
    try:
        with uow_cls(session) as uow:
            uow.chat_stream_events.append_events(uuid.UUID(run_id), events)
    except Exception:
        logger.exception(
            "Failed to persist chat stream journal run_id=%s count=%s",
            run_id,
            len(events),
        )
    finally:
        session.close()


def load_journal_events(
    session_factory: Any, run_id: uuid.UUID, after_seq: int = 0
) -> tuple[list[dict[str, str]], str | None, Any]:
    """Return (journaled events after ``after_seq``, run status, run updated_at)."""
    uow_cls = _stream_uow_cls()
    session = session_factory()
    try:
        with uow_cls(session, read_only=True) as uow:
            rows = uow.chat_stream_events.list_events_after(
                run_id, after_seq, limit=1000
            )
            run = uow.chat_stream_runs.get(run_id)
            status = None
            updated_at = None
            if run is not None:
                status = (
                    run.status.value
                    if hasattr(run.status, "value")
                    else str(run.status)
                )
                updated_at = getattr(run, "updated_at", None)
            events = [
                {"id": str(row.seq), "event": row.event, "data": row.data}
                for row in rows
            ]
            return events, status, updated_at
    except Exception:
        logger.exception("Failed to load chat stream journal run_id=%s", run_id)
        return [], None, None
    finally:
        session.close()


async def consume_db_events(
    service: Any, run_id: str, after_seq: int
) -> AsyncIterator[dict[str, str]]:
    """Poll the durable journal until the run reaches a terminal status."""
    cursor = after_seq or 0
    total_timeout = float(settings.CHAT_STREAM_TOTAL_TIMEOUT_SECONDS or 600)
    started = time.monotonic()
    yielded_total = 0
    while True:
        events, status, updated_at = await asyncio.to_thread(
            service._load_journal_events, uuid.UUID(run_id), cursor
        )
        for event in events:
            try:
                cursor = max(cursor, int(event.get("id") or 0))
            except (TypeError, ValueError):
                pass
            yielded_total += 1
            yield event
        if status in {"started", "streaming"} and service._is_stale_timestamp(updated_at):
            await asyncio.to_thread(service._reclaim_stale_run_by_id, run_id)
            continue
        if status is not None and status not in {"started", "streaming"}:
            if events:
                continue
            return
        if status is None and yielded_total == 0 and time.monotonic() - started > 5:
            return
        if time.monotonic() - started > total_timeout:
            logger.warning(
                "Durable journal resume timed out run_id=%s cursor=%s",
                run_id,
                cursor,
            )
            return
        await asyncio.sleep(0.25)


def is_stale_timestamp(updated: Any) -> bool:
    if updated is None:
        return False
    if getattr(updated, "tzinfo", None) is None:
        updated = updated.replace(tzinfo=timezone.utc)
    stale_after = int(settings.CHAT_STREAM_STALE_RUN_SECONDS or 30)
    return (datetime.now(timezone.utc) - updated).total_seconds() > stale_after


def is_stale_run(run: Any) -> bool:
    updated = getattr(run, "updated_at", None) or getattr(run, "created_at", None)
    return is_stale_timestamp(updated)


def touch_run(session_factory: Any, run_id: str) -> None:
    """Advance the run heartbeat (producer lease) timestamp."""
    uow_cls = _stream_uow_cls()
    session = session_factory()
    try:
        with uow_cls(session) as uow:
            uow.chat_stream_runs.touch(uuid.UUID(run_id))
    except Exception as touch_error:
        logger.warning(
            "Chat stream heartbeat touch failed run_id=%s error_type=%s",
            run_id,
            type(touch_error).__name__,
        )
    finally:
        session.close()


async def heartbeat_run(service: Any, run_id: str) -> None:
    interval = float(settings.CHAT_STREAM_RUN_HEARTBEAT_SECONDS or 5.0)
    if interval <= 0:
        interval = 5.0
    try:
        while True:
            await asyncio.sleep(interval)
            await asyncio.to_thread(service._touch_run, run_id)
    except asyncio.CancelledError:
        return


def reclaim_stale_run_by_id(service: Any, run_id: str) -> None:
    if get_stream_registry().get(run_id) is not None:
        return
    uow_cls = _stream_uow_cls()
    session = service.session_factory()
    try:
        with uow_cls(session, read_only=True) as uow:
            run = uow.chat_stream_runs.get(uuid.UUID(run_id))
            if run is not None and run.session is not None:
                _ = run.session.project_id
            session.expunge_all()
    finally:
        session.close()
    if run is None or not service._is_stale_run(run):
        return
    service._reclaim_stale_run(run)


def reclaim_stale_run(service: Any, run: Any) -> None:
    """Settle a STARTED/STREAMING run whose owner is gone as FAILED."""
    if get_stream_registry().get(str(run.id)) is not None:
        return
    uow_cls = _stream_uow_cls()
    try:
        created = getattr(run, "created_at", None)
        if created is not None and getattr(created, "tzinfo", None) is None:
            created = created.replace(tzinfo=timezone.utc)
        age_seconds = (
            max(0.0, (datetime.now(timezone.utc) - created).total_seconds())
            if created is not None
            else 0.0
        )
        prepared = PreparedChatStream(
            run_id=run.id,
            user_id=run.user_id,
            session_id=run.session_id,
            user_message_id=run.user_message_id,
            assistant_message_id=run.assistant_message_id,
            messages=[],
            sac_task_id=getattr(run, "sac_task_id", None) or run.id,
            client_request_id=getattr(run, "client_request_id", None),
            project_id=(
                run.session.project_id
                if getattr(run, "session", None) is not None
                else None
            ),
        )
        content = ""
        if run.assistant_message_id is not None:
            message = service.message_repo.get(run.assistant_message_id)
            content = (message.content or "") if message is not None else ""
        session = service.session_factory()
        try:
            with uow_cls(session, read_only=True) as uow:
                next_seq = uow.chat_stream_events.max_seq(run.id) + 1
        finally:
            session.close()
        terminal_event = service.streamer._create_event(
            next_seq,
            "error",
            {
                "message_id": str(run.assistant_message_id),
                "code": "worker_lost",
                "message": (
                    "The worker executing this stream was lost; "
                    "please resend your message."
                ),
            },
        )
        service._persist_stream_events(str(run.id), [terminal_event])
        service.outcome.mark_failed(
            prepared,
            content,
            "worker_lost",
            "Worker lost before stream completed",
            time.perf_counter() - age_seconds,
            None,
            session_events=[],
        )
        logger.info("Reclaimed stale chat stream run_id=%s", run.id)
    except Exception:
        logger.exception(
            "Failed to reclaim stale chat stream run_id=%s",
            getattr(run, "id", None),
        )


def reap_stale_streaming_runs(service: Any) -> int:
    """Startup/lazy sweep: settle STARTED/STREAMING runs whose owner is gone."""
    uow_cls = _stream_uow_cls()
    stale_after = int(settings.CHAT_STREAM_STALE_RUN_SECONDS or 30)
    cutoff = datetime.now(timezone.utc) - timedelta(seconds=stale_after)
    session = service.session_factory()
    try:
        with uow_cls(session, read_only=True) as uow:
            runs = uow.chat_stream_runs.list_stale_streaming_runs(cutoff)
            for run in runs:
                session_obj = getattr(run, "session", None)
                if session_obj is not None:
                    _ = session_obj.project_id
            session.expunge_all()
    finally:
        session.close()
    reaped = 0
    for run in runs:
        if get_stream_registry().get(str(run.id)) is not None:
            continue
        service._reclaim_stale_run(run)
        reaped += 1
    if reaped:
        logger.info("Reaped %s stale chat stream run(s)", reaped)
    return reaped
