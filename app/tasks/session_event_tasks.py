"""Celery tasks for the session event log lifecycle (beat-driven).

- ``backfill_session_events_task`` (hourly): synthesise missing events from
  ``chat_messages`` via the canonical ``backfill_one_session`` logic.
- ``archive_cold_session_events_task`` (daily): export idle sessions to
  sha256-verified cold archives, then stub their hot payloads.
- ``purge_session_event_payloads_task`` (daily, offset from archive):
  strip heavy payloads past retention; delete rows only for soft-deleted
  sessions past retention.

All heavy lifting lives in ``app/services/chat/session_event_lifecycle.py``
(also used by the retention CLI — one source of truth). Per-session
failures are counted in the returned stats and never stop the batch;
global failures roll back and propagate typed (DatabaseTask session scope).
"""
import logging

from app.config.settings import settings
from app.observability.metrics import SESSION_EVENT_LIFECYCLE_TOTAL
from app.tasks.celery_app import celery_app
from app.tasks.ingestion_tasks import DatabaseTask
from app.services.chat.session_event_lifecycle import (
    archive_cold_sessions,
    backfill_missing_session_events,
    purge_session_events,
)

logger = logging.getLogger(__name__)


def _record_lifecycle_result(operation: str, stats: dict) -> None:
    result = "partial_failure" if int(stats.get("errors", 0) or 0) else "success"
    SESSION_EVENT_LIFECYCLE_TOTAL.labels(
        operation=operation, result=result
    ).inc()


@celery_app.task(
    name="app.tasks.session_event_tasks.backfill_session_events_task",
    bind=True,
    base=DatabaseTask,
    max_retries=2,
)
def backfill_session_events_task(self, limit_sessions: int = 50) -> dict:
    try:
        with self.session_scope() as db:
            stats = backfill_missing_session_events(
                db, limit_sessions=int(limit_sessions)
            )
    except Exception:
        SESSION_EVENT_LIFECYCLE_TOTAL.labels(
            operation="backfill", result="failure"
        ).inc()
        raise
    _record_lifecycle_result("backfill", stats)
    logger.info("Session event backfill done: %s", stats)
    return stats


@celery_app.task(
    name="app.tasks.session_event_tasks.archive_cold_session_events_task",
    bind=True,
    base=DatabaseTask,
    max_retries=2,
)
def archive_cold_session_events_task(
    self,
    cold_after_days: int | None = None,
    limit_sessions: int = 100,
    dry_run: bool = False,
) -> dict:
    if not settings.SESSION_EVENT_ARCHIVE_ENABLED and not dry_run:
        stats = {"enabled": False, "archived_sessions": 0, "errors": 0}
        SESSION_EVENT_LIFECYCLE_TOTAL.labels(
            operation="archive", result="disabled"
        ).inc()
        logger.info("Cold archive disabled by SESSION_EVENT_ARCHIVE_ENABLED: %s", stats)
        return stats
    days = settings.SESSION_EVENT_COLD_AFTER_DAYS if cold_after_days is None else int(cold_after_days)
    try:
        with self.session_scope() as db:
            stats = archive_cold_sessions(
                db,
                cold_after_days=days,
                limit_sessions=int(limit_sessions),
                dry_run=bool(dry_run),
            )
    except Exception:
        SESSION_EVENT_LIFECYCLE_TOTAL.labels(
            operation="archive", result="failure"
        ).inc()
        raise
    _record_lifecycle_result("archive", stats)
    logger.info("Cold session event archive done: %s", stats)
    return stats


@celery_app.task(
    name="app.tasks.session_event_tasks.purge_session_event_payloads_task",
    bind=True,
    base=DatabaseTask,
    max_retries=2,
)
def purge_session_event_payloads_task(
    self,
    payload_retention_days: int | None = None,
    dry_run: bool = False,
    delete_rows: bool = True,
) -> dict:
    days = (
        settings.SESSION_EVENT_PAYLOAD_RETENTION_DAYS
        if payload_retention_days is None
        else int(payload_retention_days)
    )
    try:
        with self.session_scope() as db:
            stats = purge_session_events(
                db,
                retention_days=days,
                dry_run=bool(dry_run),
                delete_rows=bool(delete_rows),
            )
    except Exception:
        SESSION_EVENT_LIFECYCLE_TOTAL.labels(
            operation="purge", result="failure"
        ).inc()
        raise
    _record_lifecycle_result("purge", stats)
    logger.info("Session event payload purge done: %s", stats)
    return stats
