"""Session event log lifecycle: backfill, cold archive, payload retention.

Single source of truth shared by the Celery beat tasks
(``app/tasks/session_event_tasks.py``) and the thin CLI scripts
(``scripts/backfill_session_events.py`` / ``scripts/retention_session_events.py``).

Tier 1 — cold archive (DeepSeek-Harness style): a session idle past
``SESSION_EVENT_COLD_AFTER_DAYS`` is exported (all events, ``seq`` ascending)
to one gzip JSONL archive, verified by sha256 read-back, indexed in
``session_event_archives``, and only then are its hot payloads replaced by
``{"archived": true, "archive_key": ..., "seq": ...}`` stubs (rows kept).

Tier 2 — payload purge: heavy ``loop.*``/``tool.*`` payloads older than
``SESSION_EVENT_PAYLOAD_RETENTION_DAYS`` are replaced by a ``{"purged":
true}`` stub; event rows are deleted outright only for soft-deleted
sessions whose ``deleted_at`` is past that threshold — never by age alone.

Storage: the project has no S3/MinIO abstraction in application code (MinIO
exists only in the observability compose for Langfuse), so archives go
through the small ``LocalArchiveStorage`` file backend rooted at
``SESSION_EVENT_ARCHIVE_ROOT``. The store is injectable
(``write_bytes``/``read_bytes``/``backend_name``) so tests and a future S3
backend need no changes here. Limitation: local-file archives are only as
durable as that volume — point ``SESSION_EVENT_ARCHIVE_ROOT`` at a mounted
volume in production (see docker-compose.production.yml).
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import logging
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import delete, exists, func, or_, select
from sqlalchemy.orm.attributes import flag_modified

from app.core.logger import service_boundary
from app.models.chat_message import ChatMessage
from app.models.chat_session import ChatSession
from app.models.session_event import SessionEvent
from app.models.session_event_archive import SessionEventArchive
from app.repositories.session_event import SessionEventRepository
from app.services.chat.session_events import append_session_events

logger = logging.getLogger(__name__)

#: Event types whose rows stay in the hot table as a minimal frame after
#: cold archiving (payload still stubbed); the projector/trace views keep
#: the turn skeleton without the heavy content.
FRAME_EVENT_TYPES = frozenset(
    {"turn.started", "message.user", "message.assistant", "turn.finished"}
)
_HEAVY_PREFIXES = ("loop.", "tool.")
_BATCH = 500


def _as_aware(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _now(now: datetime | None) -> datetime:
    return _as_aware(now) if now is not None else datetime.now(timezone.utc)


def _is_stub(payload: Any) -> bool:
    return isinstance(payload, dict) and bool(payload.get("archived") or payload.get("purged"))


# ------------------------------------------------------------------- storage

class LocalArchiveStorage:
    """File-backed archive store rooted at ``SESSION_EVENT_ARCHIVE_ROOT``."""

    backend_name = "local_file"

    def __init__(self, root: str | Path | None = None):
        if root is None:
            from app.config.settings import settings

            root = settings.SESSION_EVENT_ARCHIVE_ROOT
        self.root = Path(root)

    def _path(self, key: str) -> Path:
        path = (self.root / key).resolve()
        if self.root.resolve() not in path.parents and path != self.root.resolve():
            raise ValueError(f"archive key escapes storage root: {key!r}")
        return path

    def write_bytes(self, key: str, data: bytes) -> str:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
        return key

    def read_bytes(self, key: str) -> bytes:
        return self._path(key).read_bytes()


def _storage(storage: Any | None, root: str | Path | None) -> Any:
    if storage is not None:
        return storage
    return LocalArchiveStorage(root)


# -------------------------------------------------------------- (de)serialise

def event_to_record(row: Any) -> dict[str, Any]:
    created = getattr(row, "created_at", None)
    return {
        "id": str(row.id) if getattr(row, "id", None) is not None else None,
        "session_id": str(row.session_id),
        "run_id": str(row.run_id) if getattr(row, "run_id", None) else None,
        "seq": int(row.seq),
        "event_type": row.event_type,
        "schema_version": int(getattr(row, "schema_version", 1) or 1),
        "payload": row.payload or {},
        "created_at": created.isoformat() if hasattr(created, "isoformat") else created,
    }


def serialize_events(rows: list[Any]) -> bytes:
    """Gzip JSONL bytes (one event per line), deterministic (mtime=0)."""
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", mtime=0) as archive:
        for row in rows:
            record = event_to_record(row)
            archive.write((json.dumps(record, ensure_ascii=False, default=str) + "\n").encode("utf-8"))
    return buffer.getvalue()


def _parse_archive_bytes(data: bytes) -> list[dict[str, Any]]:
    raw = gzip.decompress(data).decode("utf-8")
    events = [json.loads(line) for line in raw.splitlines() if line.strip()]
    events.sort(key=lambda e: int(e.get("seq") or 0))
    return events


@service_boundary("Load Archived Session Events")
def load_archived_session_events(
    archive_row: Any,
    *,
    storage: Any | None = None,
    archive_root: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Read one archive back, verify its sha256, return events by ``seq``."""
    key = str(archive_row.archive_key)
    data = _storage(storage, archive_root).read_bytes(key)
    digest = hashlib.sha256(data).hexdigest()
    expected = str(getattr(archive_row, "sha256", "") or "")
    if expected and digest != expected:
        raise ValueError(
            f"archive sha256 mismatch for {key}: expected {expected}, got {digest}"
        )
    return _parse_archive_bytes(data)


# ------------------------------------------------------------------ backfill

def _archived_message_ids(db: Any, session_id: Any, storage: Any | None) -> set[str]:
    """Message ids already covered by a verified archive (cold sessions whose
    hot payloads are stubs must not be backfilled a second time)."""
    ids: set[str] = set()
    rows = db.scalars(
        select(SessionEventArchive).where(
            SessionEventArchive.session_id == session_id,
            SessionEventArchive.status == "complete",
        )
    ).all()
    for archive in rows:
        for event in load_archived_session_events(archive, storage=storage):
            if event.get("event_type") in ("message.user", "message.assistant"):
                message_id = (event.get("payload") or {}).get("message_id")
                if message_id:
                    ids.add(str(message_id))
    return ids


def _backfill_candidate_ids(db: Any, limit_sessions: int) -> list[Any]:
    """Sessions with no message events yet first, then partially logged ones."""
    has_message_event = exists(
        select(SessionEvent.id).where(
            SessionEvent.session_id == ChatMessage.session_id,
            SessionEvent.event_type.in_(("message.user", "message.assistant")),
        )
    )
    base = (
        select(ChatMessage.session_id)
        .where(ChatMessage.is_deleted.is_(False))
        .distinct()
        .order_by(ChatMessage.session_id)
    )
    fresh = list(db.scalars(base.where(~has_message_event).limit(limit_sessions)).all())
    if len(fresh) >= limit_sessions:
        return fresh
    rest = list(
        db.scalars(base.where(has_message_event).limit(limit_sessions - len(fresh))).all()
    )
    seen = {str(s) for s in fresh}
    return fresh + [s for s in rest if str(s) not in seen]


@service_boundary("Backfill Missing Session Events")
def backfill_missing_session_events(
    db: Any,
    *,
    limit_sessions: int = 50,
    dry_run: bool = False,
    storage: Any | None = None,
) -> dict[str, int]:
    """Backfill missing events via the canonical script logic
    (``backfill_one_session`` + parent ordering). Commits per session;
    one failing session is logged/counted and never stops the batch.
    Idempotent: existing message ids (hot or archived) are skipped."""
    from scripts.backfill_session_events import (
        _existing_message_ids,
        _load_messages,
        backfill_one_session,
    )

    totals = {
        "scanned": 0,
        "sessions_backfilled": 0,
        "skipped_existing": 0,
        "messages": 0,
        "events": 0,
        "errors": 0,
    }
    for session_id in _backfill_candidate_ids(db, int(limit_sessions)):
        totals["scanned"] += 1
        try:
            messages = _load_messages(db, session_id)
            existing = _existing_message_ids(db, session_id)
            if _session_has_archive(db, session_id):
                existing |= _archived_message_ids(db, session_id, storage)

            def _append(sid: Any, evts: list[dict[str, Any]]) -> None:
                append_session_events(db, session_id=sid, run_id=None, events=evts)

            stats = backfill_one_session(
                session_id, messages, existing, dry_run=dry_run, append_fn=_append
            )
            if not dry_run and stats["events"]:
                db.commit()
            elif dry_run:
                db.rollback()
            for key in ("sessions_backfilled", "skipped_existing", "messages", "events"):
                totals[key] += stats[key]
        except Exception:
            totals["errors"] += 1
            try:
                db.rollback()
            except Exception:
                logger.exception("rollback failed after backfill error session=%s", session_id)
            logger.exception("session event backfill failed session=%s", session_id)
    return totals


def _session_has_archive(db: Any, session_id: Any) -> bool:
    return bool(
        db.execute(
            select(SessionEventArchive.id)
            .where(
                SessionEventArchive.session_id == session_id,
                SessionEventArchive.status == "complete",
            )
            .limit(1)
        ).first()
    )


# --------------------------------------------------------------- cold archive

def _covered_seq_to(db: Any, session_id: Any) -> int:
    value = db.execute(
        select(func.max(SessionEventArchive.seq_to)).where(
            SessionEventArchive.session_id == session_id,
            SessionEventArchive.status == "complete",
        )
    ).scalar()
    return int(value or 0)


def archive_key(session_id: Any, seq_from: int, seq_to: int) -> str:
    return f"{session_id}/seq_{int(seq_from):020d}-{int(seq_to):020d}.jsonl.gz"


@service_boundary("Archive One Session")
def archive_one_session(
    db: Any,
    session_id: Any,
    *,
    cutoff: datetime,
    storage: Any | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Archive one session's uncovered events; stub hot payloads only after
    the archive is written and sha256-verified by read-back. Commits once
    (archive row + stubs) unless dry-run. Raises on verification failure —
    callers own per-session error handling/rollback."""
    cutoff = _as_aware(cutoff)
    result: dict[str, Any] = {
        "session_id": str(session_id),
        "archived": False,
        "skipped": None,
        "events": 0,
        "bytes": 0,
        "payloads_stripped": 0,
        "archive_key": None,
        "sha256": None,
    }
    covered_to = _covered_seq_to(db, session_id)
    rows = list(
        db.scalars(
            select(SessionEvent)
            .where(SessionEvent.session_id == session_id, SessionEvent.seq > covered_to)
            .order_by(SessionEvent.seq.asc())
        ).all()
    )
    if not rows:
        result["skipped"] = "already_archived" if covered_to else "no_events"
        return result
    last_activity = db.execute(
        select(func.max(SessionEvent.created_at)).where(
            SessionEvent.session_id == session_id
        )
    ).scalar()
    if last_activity is None or _as_aware(last_activity) >= cutoff:
        result["skipped"] = "not_cold"
        return result
    rows = [r for r in rows if r.created_at is None or _as_aware(r.created_at) < cutoff]
    if not rows:
        result["skipped"] = "not_cold"
        return result

    seq_from, seq_to = int(rows[0].seq), int(rows[-1].seq)
    existing_row = db.execute(
        select(SessionEventArchive).where(
            SessionEventArchive.session_id == session_id,
            SessionEventArchive.seq_from == seq_from,
            SessionEventArchive.seq_to == seq_to,
        )
    ).scalars().first()
    if existing_row is not None:
        result["skipped"] = "already_archived"
        return result

    key = archive_key(session_id, seq_from, seq_to)
    data = serialize_events(rows)
    digest = hashlib.sha256(data).hexdigest()
    result.update(
        {"events": len(rows), "bytes": len(data), "archive_key": key, "sha256": digest}
    )
    if dry_run:
        result["would_archive"] = True
        result["payloads_stripped"] = len(rows)
        return result

    store = _storage(storage, None)
    store.write_bytes(key, data)
    read_back = store.read_bytes(key)
    if hashlib.sha256(read_back).hexdigest() != digest:
        raise RuntimeError(f"archive verification failed for {key}: sha256 mismatch on read-back")

    db.add(
        SessionEventArchive(
            id=uuid.uuid4(),
            session_id=session_id,
            archive_key=key,
            storage_backend=str(getattr(store, "backend_name", "local_file")),
            sha256=digest,
            bytes=len(data),
            event_count=len(rows),
            seq_from=seq_from,
            seq_to=seq_to,
            archived_at=_now(None),
            status="complete",
        )
    )
    db.flush()
    stripped = 0
    for start in range(0, len(rows), _BATCH):
        for row in rows[start:start + _BATCH]:
            row.payload = {"archived": True, "archive_key": key, "seq": int(row.seq)}
            flag_modified(row, "payload")
            stripped += 1
        db.flush()
    db.commit()
    result.update({"archived": True, "payloads_stripped": stripped})
    return result


@service_boundary("Archive Cold Session Events")
def archive_cold_sessions(
    db: Any,
    *,
    cold_after_days: int = 90,
    limit_sessions: int = 100,
    dry_run: bool = False,
    storage: Any | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Archive every session idle past ``cold_after_days`` (bounded batch).
    Per-session failures are counted, rolled back, and never stop the batch."""
    cutoff = _now(now) - timedelta(days=int(cold_after_days))
    covered_to = (
        select(func.max(SessionEventArchive.seq_to))
        .where(
            SessionEventArchive.session_id == SessionEvent.session_id,
            SessionEventArchive.status == "complete",
        )
        .correlate(SessionEvent)
        .scalar_subquery()
    )
    candidate_ids = list(
        db.scalars(
            select(SessionEvent.session_id)
            .group_by(SessionEvent.session_id)
            .having(
                func.max(SessionEvent.created_at) < cutoff,
                func.max(SessionEvent.seq) > func.coalesce(covered_to, 0),
            )
            .order_by(SessionEvent.session_id)
            .limit(int(limit_sessions))
        ).all()
    )
    totals: dict[str, Any] = {
        "scanned": 0,
        "archived_sessions": 0,
        "skipped_sessions": 0,
        "errors": 0,
        "events_archived": 0,
        "bytes_archived": 0,
        "payloads_stripped": 0,
        "would_archive_sessions": 0,
    }
    for session_id in candidate_ids:
        totals["scanned"] += 1
        try:
            res = archive_one_session(
                db, session_id, cutoff=cutoff, storage=storage, dry_run=dry_run
            )
        except Exception:
            totals["errors"] += 1
            try:
                db.rollback()
            except Exception:
                logger.exception("rollback failed after archive error session=%s", session_id)
            logger.exception("cold archive failed session=%s", session_id)
            continue
        if res.get("would_archive"):
            totals["would_archive_sessions"] += 1
            totals["events_archived"] += int(res["events"])
            totals["bytes_archived"] += int(res["bytes"])
            totals["payloads_stripped"] += int(res["payloads_stripped"])
        elif res["archived"]:
            totals["archived_sessions"] += 1
            totals["events_archived"] += int(res["events"])
            totals["bytes_archived"] += int(res["bytes"])
            totals["payloads_stripped"] += int(res["payloads_stripped"])
        else:
            totals["skipped_sessions"] += 1
    return totals


# --------------------------------------------------------------------- purge

@service_boundary("Purge Heavy Session Event Payloads")
def purge_heavy_payloads(
    db: Any,
    *,
    retention_days: int = 180,
    dry_run: bool = False,
    now: datetime | None = None,
    batch_size: int = _BATCH,
    max_batches: int = 200,
) -> dict[str, int]:
    """Stub payloads of ``loop.*``/``tool.*`` events older than retention."""
    cutoff = _now(now) - timedelta(days=int(retention_days))
    repository = SessionEventRepository(db)
    purged = 0
    candidates = 0
    batches = 0
    cursor_created_at = None
    cursor_id = None
    while max_batches <= 0 or batches < max_batches:
        rows = repository.list_heavy_payloads_before(
            cutoff,
            limit=batch_size,
            after_created_at=cursor_created_at,
            after_id=cursor_id,
        )
        if not rows:
            break
        batches += 1
        candidates += len(rows)
        for row in rows:
            if _is_stub(row.payload):
                continue
            purged += 1
            if not dry_run:
                row.payload = {"purged": True}
                flag_modified(row, "payload")
        if not dry_run:
            db.commit()
        cursor_created_at = rows[-1].created_at
        cursor_id = rows[-1].id
    if dry_run:
        db.rollback()
    return {"payloads_purged": purged, "candidates": candidates}


@service_boundary("Delete Soft-Deleted Session Events")
def delete_soft_deleted_session_events(
    db: Any,
    *,
    retention_days: int = 180,
    dry_run: bool = False,
    now: datetime | None = None,
    batch_size: int = _BATCH,
    limit_sessions: int = 1000,
) -> dict[str, int]:
    """Delete event rows only for soft-deleted sessions past retention."""
    cutoff = _now(now) - timedelta(days=int(retention_days))
    session_ids = list(
        db.scalars(
            select(ChatSession.id)
            .where(
                ChatSession.is_deleted.is_(True),
                ChatSession.deleted_at.is_not(None),
                ChatSession.deleted_at < cutoff,
            )
            .limit(int(limit_sessions))
        ).all()
    )
    deleted = 0
    for start in range(0, len(session_ids), int(batch_size)):
        chunk = session_ids[start:start + int(batch_size)]
        count = int(
            db.execute(
                select(func.count(SessionEvent.id)).where(
                    SessionEvent.session_id.in_(chunk)
                )
            ).scalar()
            or 0
        )
        deleted += count
        if not dry_run and count:
            db.execute(delete(SessionEvent).where(SessionEvent.session_id.in_(chunk)))
            db.commit()
    if dry_run:
        db.rollback()
    return {"soft_deleted_sessions": len(session_ids), "rows_deleted": deleted}


@service_boundary("Purge Session Events")
def purge_session_events(
    db: Any,
    *,
    retention_days: int = 180,
    dry_run: bool = False,
    delete_rows: bool = True,
    now: datetime | None = None,
) -> dict[str, int]:
    """Tier-2 retention in one call: heavy-payload purge, then (opt-in via
    ``delete_rows``) outright row deletion for stale soft-deleted sessions."""
    stats = purge_heavy_payloads(db, retention_days=retention_days, dry_run=dry_run, now=now)
    if delete_rows:
        stats.update(
            delete_soft_deleted_session_events(
                db, retention_days=retention_days, dry_run=dry_run, now=now
            )
        )
    else:
        stats.update({"soft_deleted_sessions": 0, "rows_deleted": 0})
    return stats
