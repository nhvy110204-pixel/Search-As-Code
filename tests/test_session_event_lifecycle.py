"""Session event lifecycle: backfill task logic, cold archive, purge.

Uses a real in-memory SQLite session with hand-written DDL (same pattern as
test_session_events.py's endpoint fixture; production JSONB/gen_random_uuid
defaults are PostgreSQL-only) plus a dict-backed fake archive storage.
"""
from __future__ import annotations

import hashlib
import importlib.util
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine, select, text
from sqlalchemy.orm import Session

from app.config.settings import settings
from app.models.chat_message import ChatMessage
from app.models.chat_session import ChatSession
from app.models.session_event import SessionEvent
from app.models.session_event_archive import SessionEventArchive
from app.services.chat.session_event_lifecycle import (
    archive_cold_sessions,
    backfill_missing_session_events,
    load_archived_session_events,
    purge_session_events,
)
from app.shared.enums import MessageRole

NOW = datetime(2026, 12, 27, 12, 0, 0, tzinfo=timezone.utc)
OLD = NOW - timedelta(days=200)

_DDL = [
    """CREATE TABLE chat_sessions (
        id CHAR(32) PRIMARY KEY, user_id CHAR(32) NOT NULL,
        project_id CHAR(32) NOT NULL, title VARCHAR(255),
        llm_key_id CHAR(32), created_at DATETIME NOT NULL,
        updated_at DATETIME NOT NULL, is_deleted BOOLEAN NOT NULL,
        deleted_at DATETIME, metadata_ JSON NOT NULL)""",
    """CREATE TABLE chat_messages (
        id CHAR(32) PRIMARY KEY, session_id CHAR(32) NOT NULL,
        parent_id CHAR(32), role VARCHAR(20) NOT NULL, content TEXT NOT NULL,
        status VARCHAR(20) NOT NULL, prompt_tokens INTEGER NOT NULL,
        completion_tokens INTEGER NOT NULL, created_at DATETIME NOT NULL,
        updated_at DATETIME NOT NULL, is_deleted BOOLEAN NOT NULL,
        deleted_at DATETIME, metadata_ JSON NOT NULL)""",
    """CREATE TABLE session_events (
        id CHAR(32) PRIMARY KEY, session_id CHAR(32) NOT NULL,
        run_id CHAR(32), seq INTEGER NOT NULL, event_type VARCHAR(64) NOT NULL,
        payload JSON NOT NULL, schema_version INTEGER NOT NULL,
        created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP, UNIQUE(session_id, seq))""",
    """CREATE TABLE session_event_archives (
        id CHAR(32) PRIMARY KEY, session_id CHAR(32) NOT NULL,
        archive_key VARCHAR(512) NOT NULL UNIQUE, storage_backend VARCHAR(32) NOT NULL,
        sha256 VARCHAR(64) NOT NULL, bytes INTEGER NOT NULL,
        event_count INTEGER NOT NULL, seq_from INTEGER NOT NULL,
        seq_to INTEGER NOT NULL, archived_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
        status VARCHAR(32) NOT NULL, created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
        updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP, UNIQUE(session_id, seq_from, seq_to))""",
]


class FakeStorage:
    backend_name = "fake"

    def __init__(self):
        self.objects: dict[str, bytes] = {}

    def write_bytes(self, key, data):
        self.objects[key] = bytes(data)
        return key

    def read_bytes(self, key):
        return self.objects[key]


@pytest.fixture()
def engine():
    eng = create_engine("sqlite://")
    with eng.begin() as conn:
        for ddl in _DDL:
            conn.execute(text(ddl))
    yield eng
    eng.dispose()


@pytest.fixture()
def db(engine):
    session = Session(engine)
    yield session
    session.close()


def _session(db, *, session_id=None, is_deleted=False, deleted_at=None):
    session_id = session_id or uuid.uuid4()
    db.add(ChatSession(
        id=session_id, user_id=uuid.uuid4(), project_id=uuid.uuid4(), title="t",
        created_at=OLD, updated_at=OLD, is_deleted=is_deleted,
        deleted_at=deleted_at, metadata_={},
    ))
    return session_id


def _message(db, session_id, role, content, *, parent_id=None, created_at, metadata=None):
    row = ChatMessage(
        id=uuid.uuid4(), session_id=session_id, parent_id=parent_id,
        role=role, content=content, status="completed",
        prompt_tokens=0, completion_tokens=0,
        created_at=created_at, updated_at=created_at, is_deleted=False,
        metadata_=metadata or {},
    )
    db.add(row)
    return row


def _event(db, session_id, seq, event_type, payload, *, created_at):
    row = SessionEvent(
        id=uuid.uuid4(), session_id=session_id, run_id=None, seq=seq,
        event_type=event_type, payload=payload, schema_version=2,
        created_at=created_at,
    )
    db.add(row)
    return row


def _events(db, session_id):
    db.expire_all()
    return list(db.scalars(
        select(SessionEvent).where(SessionEvent.session_id == session_id)
        .order_by(SessionEvent.seq)
    ).all())


# ------------------------------------------------------------------ backfill

def test_backfill_task_logic_parent_order_and_idempotent(db):
    session_id = _session(db)
    user = _message(db, session_id, MessageRole.USER, "Q?", created_at=NOW)
    # Assistant timestamp skews earlier than its user parent.
    _message(db, session_id, MessageRole.ASSISTANT, "A!", parent_id=user.id,
             created_at=NOW - timedelta(seconds=30))
    db.commit()

    stats = backfill_missing_session_events(db, limit_sessions=50)
    assert stats["sessions_backfilled"] == 1 and stats["errors"] == 0
    rows = _events(db, session_id)
    assert [r.event_type for r in rows] == [
        "turn.started", "message.user", "message.assistant", "turn.finished",
    ]
    assert rows[1].payload["content"] == "Q?"
    assert rows[2].payload["parent_message_id"] == str(user.id)

    again = backfill_missing_session_events(db, limit_sessions=50)
    assert again["messages"] == 0 and again["events"] == 0
    assert len(_events(db, session_id)) == 4  # no duplicates


def test_backfill_one_failing_session_does_not_stop_others(db, monkeypatch):
    import scripts.backfill_session_events as backfill_module

    bad_id = _session(db)
    good_id = _session(db)
    for sid in (bad_id, good_id):
        u = _message(db, sid, MessageRole.USER, f"q-{sid}", created_at=NOW)
        _message(db, sid, MessageRole.ASSISTANT, "a", parent_id=u.id, created_at=NOW)
    db.commit()

    original_load = backfill_module._load_messages

    def flaky_load(db_, session_id):
        if session_id == bad_id:
            raise RuntimeError("simulated load failure")
        return original_load(db_, session_id)

    monkeypatch.setattr(backfill_module, "_load_messages", flaky_load)
    stats = backfill_missing_session_events(db, limit_sessions=50)
    assert stats["errors"] == 1
    assert stats["sessions_backfilled"] == 1
    assert _events(db, bad_id) == []
    assert len(_events(db, good_id)) == 4


# ------------------------------------------------------------------- archive

def _seed_cold_session(db, *, created_at=OLD):
    session_id = _session(db)
    _event(db, session_id, 1, "turn.started", {"user_message_id": "u1"}, created_at=created_at)
    _event(db, session_id, 2, "message.user",
           {"message_id": "u1", "content": "hello"}, created_at=created_at)
    _event(db, session_id, 3, "loop.round", {"round": 1, "text_chars": 10}, created_at=created_at)
    _event(db, session_id, 4, "tool.call",
           {"call_id": "c1", "name": "retrieval.query", "args": {"q": "x"}}, created_at=created_at)
    _event(db, session_id, 5, "message.assistant",
           {"message_id": "a1", "content": "answer"}, created_at=created_at)
    db.commit()
    return session_id


def test_cold_archive_roundtrip_sha_and_stub(db):
    session_id = _seed_cold_session(db)
    recent_id = _session(db)
    _event(db, recent_id, 1, "loop.round", {"big": "recent"}, created_at=NOW - timedelta(days=1))
    db.commit()
    storage = FakeStorage()

    stats = archive_cold_sessions(db, cold_after_days=90, storage=storage, now=NOW)
    assert stats["archived_sessions"] == 1 and stats["errors"] == 0
    assert stats["events_archived"] == 5

    archives = list(db.scalars(select(SessionEventArchive)).all())
    assert len(archives) == 1
    archive = archives[0]
    assert archive.session_id == session_id
    assert str(archive.storage_backend) == "fake"
    assert archive.event_count == 5 and archive.seq_from == 1 and archive.seq_to == 5
    stored = storage.objects[archive.archive_key]
    assert hashlib.sha256(stored).hexdigest() == archive.sha256
    assert archive.bytes == len(stored)

    loaded = load_archived_session_events(archive, storage=storage)
    assert [e["seq"] for e in loaded] == [1, 2, 3, 4, 5]
    assert loaded[1]["payload"]["content"] == "hello"
    assert loaded[3]["payload"]["name"] == "retrieval.query"

    # Hot rows kept as stubs; recent session untouched.
    rows = _events(db, session_id)
    assert [r.event_type for r in rows][1] == "message.user"
    assert all(r.payload.get("archived") is True for r in rows)
    assert all(r.payload["archive_key"] == archive.archive_key for r in rows)
    assert _events(db, recent_id)[0].payload == {"big": "recent"}

    # Idempotent rerun: no second archive, no new object.
    stats2 = archive_cold_sessions(db, cold_after_days=90, storage=storage, now=NOW)
    assert stats2["archived_sessions"] == 0 and stats2["scanned"] == 0
    assert len(list(db.scalars(select(SessionEventArchive)).all())) == 1
    assert len(storage.objects) == 1

    # Corrupted archive is detected by sha256.
    storage.objects[archive.archive_key] = b"tampered"
    with pytest.raises(ValueError, match="sha256 mismatch"):
        load_archived_session_events(archive, storage=storage)


def test_archive_batch_advances_past_first_hundred_sessions(db):
    session_ids = []
    for index in range(105):
        session_id = _session(db)
        _event(
            db, session_id, 1, "message.user",
            {"message_id": f"user-{index}", "content": f"q-{index}"},
            created_at=OLD,
        )
        session_ids.append(session_id)
    db.commit()
    storage = FakeStorage()

    first = archive_cold_sessions(
        db, cold_after_days=90, limit_sessions=100, storage=storage, now=NOW
    )
    second = archive_cold_sessions(
        db, cold_after_days=90, limit_sessions=100, storage=storage, now=NOW
    )

    assert first["archived_sessions"] == 100
    assert second["archived_sessions"] == 5
    assert len(list(db.scalars(select(SessionEventArchive)).all())) == 105


def test_archive_reopened_session_archives_new_uncovered_events(db):
    session_id = _seed_cold_session(db)
    storage = FakeStorage()
    first = archive_cold_sessions(
        db, cold_after_days=90, storage=storage, now=NOW
    )
    assert first["archived_sessions"] == 1

    resumed_at = NOW + timedelta(days=100)
    _event(
        db, session_id, 6, "message.user",
        {"message_id": "u-new", "content": "new question"},
        created_at=NOW,
    )
    db.commit()
    second = archive_cold_sessions(
        db, cold_after_days=90, storage=storage, now=resumed_at
    )

    assert second["archived_sessions"] == 1
    archives = list(db.scalars(
        select(SessionEventArchive)
        .where(SessionEventArchive.session_id == session_id)
        .order_by(SessionEventArchive.seq_from)
    ).all())
    assert [(row.seq_from, row.seq_to) for row in archives] == [(1, 5), (6, 6)]


def test_projector_rehydrates_archived_branch_events(db):
    from app.services.chat.event_projector import load_recent_session_events

    session_id = _seed_cold_session(db)
    storage = FakeStorage()
    archive_cold_sessions(
        db, cold_after_days=90, storage=storage, now=NOW
    )

    projected_events = load_recent_session_events(
        db,
        session_id,
        branch_message_ids=["u1", "a1"],
        storage=storage,
    )

    messages = [
        row for row in projected_events
        if row["event_type"] in ("message.user", "message.assistant")
    ]
    assert [(row["payload"]["message_id"], row["payload"]["content"]) for row in messages] == [
        ("u1", "hello"),
        ("a1", "answer"),
    ]


def test_cold_archive_dry_run_writes_nothing(db):
    session_id = _seed_cold_session(db)
    storage = FakeStorage()
    stats = archive_cold_sessions(db, cold_after_days=90, storage=storage, now=NOW, dry_run=True)
    assert stats["would_archive_sessions"] == 1
    assert list(db.scalars(select(SessionEventArchive)).all()) == []
    assert storage.objects == {}
    assert _events(db, session_id)[2].payload == {"round": 1, "text_chars": 10}


# --------------------------------------------------------------------- purge

def test_purge_heavy_only_and_soft_deleted_rows_only(db):
    active_id = _session(db)
    _event(db, active_id, 1, "message.user", {"message_id": "u", "content": "keep"}, created_at=OLD)
    _event(db, active_id, 2, "loop.round", {"heavy": True}, created_at=OLD)
    _event(db, active_id, 3, "tool.result", {"heavy": True}, created_at=OLD)
    _event(db, active_id, 4, "loop.round", {"heavy": "recent"}, created_at=NOW - timedelta(days=5))

    deleted_id = _session(db, is_deleted=True, deleted_at=OLD)
    _event(db, deleted_id, 1, "loop.round", {"heavy": True}, created_at=OLD)
    _event(db, deleted_id, 2, "message.user", {"message_id": "u", "content": "gone"}, created_at=OLD)

    recently_deleted_id = _session(db, is_deleted=True, deleted_at=NOW - timedelta(days=5))
    _event(db, recently_deleted_id, 1, "loop.round", {"heavy": True}, created_at=OLD)
    db.commit()

    stats = purge_session_events(db, retention_days=180, now=NOW, delete_rows=True)
    # Old heavy payloads stubbed everywhere (incl. sessions later row-deleted).
    active = _events(db, active_id)
    assert active[0].payload == {"message_id": "u", "content": "keep"}  # frame untouched
    assert active[1].payload == {"purged": True}
    assert active[2].payload == {"purged": True}
    assert active[3].payload == {"heavy": "recent"}  # too new
    assert len(active) == 4  # active session rows never deleted by age

    # Rows deleted outright only for the stale soft-deleted session.
    assert _events(db, deleted_id) == []
    assert len(_events(db, recently_deleted_id)) == 1
    assert stats["rows_deleted"] == 2
    assert stats["soft_deleted_sessions"] == 1


# ---------------------------------------------------------------- celery wire

def test_beat_schedule_and_routes_registered():
    import app.tasks.session_event_tasks  # noqa: F401  (registers the tasks)
    from app.tasks.celery_app import celery_app

    routes = celery_app.conf.task_routes
    for name in (
        "app.tasks.session_event_tasks.backfill_session_events_task",
        "app.tasks.session_event_tasks.archive_cold_session_events_task",
        "app.tasks.session_event_tasks.purge_session_event_payloads_task",
    ):
        assert name in celery_app.tasks
        assert routes[name]["queue"] == settings.CELERY_INGESTION_QUEUE

    beat = celery_app.conf.beat_schedule
    from celery.schedules import crontab

    assert beat["backfill-session-events"]["task"].endswith("backfill_session_events_task")
    assert beat["backfill-session-events"]["schedule"] == 3600.0
    assert beat["archive-cold-session-events"]["schedule"] == crontab(hour=0, minute=0)
    assert beat["purge-session-event-payloads"]["schedule"] == crontab(hour=1, minute=0)


def test_backfill_task_wrapper_uses_own_session(engine, db, monkeypatch):
    session_id = _session(db)
    user = _message(db, session_id, MessageRole.USER, "Q", created_at=NOW)
    _message(db, session_id, MessageRole.ASSISTANT, "A", parent_id=user.id, created_at=NOW)
    db.commit()

    monkeypatch.setattr(
        "app.tasks.ingestion_tasks.SessionLocal", lambda: Session(engine)
    )
    from app.tasks.session_event_tasks import backfill_session_events_task

    result = backfill_session_events_task.apply(args=[50])
    stats = result.get()
    assert stats["sessions_backfilled"] == 1
    assert len(_events(db, session_id)) == 4


# ------------------------------------------------------------------------ CLI

def _load_module(name, filename):
    path = Path(__file__).resolve().parents[1] / "scripts" / filename
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_help_and_retention_dry_run_default(engine, db, tmp_path, monkeypatch, capsys):
    backfill = _load_module("backfill_session_events_cli", "backfill_session_events.py")
    with pytest.raises(SystemExit) as excinfo:
        backfill.main(["--help"])
    assert excinfo.value.code == 0

    retention = _load_module("retention_session_events_cli", "retention_session_events.py")
    with pytest.raises(SystemExit) as excinfo:
        retention.main(["--help"])
    assert excinfo.value.code == 0
    assert "--dry-run" in capsys.readouterr().out

    session_id = _seed_cold_session(db)
    archive_root = tmp_path / "archives"
    monkeypatch.setattr(settings, "SESSION_EVENT_ARCHIVE_ROOT", str(archive_root))
    monkeypatch.setattr(settings, "SESSION_EVENT_ARCHIVE_ENABLED", True)
    monkeypatch.setattr(retention, "SessionLocal", lambda: Session(engine))

    # Default is dry-run: nothing written anywhere.
    assert retention.main([]) == 0
    assert list(db.scalars(select(SessionEventArchive)).all()) == []
    assert not archive_root.exists()
    assert _events(db, session_id)[2].payload == {"round": 1, "text_chars": 10}

    # Explicit apply archives for real.
    assert retention.main(["--no-dry-run"]) == 0
    archives = list(db.scalars(select(SessionEventArchive)).all())
    assert len(archives) == 1
    assert (archive_root / archives[0].archive_key).exists()
    loaded = load_archived_session_events(archives[0])
    assert [e["seq"] for e in loaded] == [1, 2, 3, 4, 5]
