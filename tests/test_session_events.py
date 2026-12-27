"""Session event log v1 (shadow): append helper, outcome settle wiring,
and the lookup endpoint.

Fake-session pattern mirrors test_chat_outcome_handler.py (recording
UnitOfWork double); the endpoint is exercised against a real in-memory
SQLite session with hand-written DDL (the production JSONB/gen_random_uuid
defaults are PostgreSQL-only, so the tables are created without them —
column names/types are what SQLAlchemy binds against).
"""
from __future__ import annotations

import contextlib
import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session
from sqlalchemy.sql.elements import TextClause

from app.api.controllers.chat import list_session_events as list_events_handler
from app.models.chat_session import ChatSession
from app.models.session_event import SessionEvent
from app.models.session_event_archive import SessionEventArchive
from app.services.chat.session_event_lifecycle import LocalArchiveStorage, archive_cold_sessions
from app.services.chat.outcome import ChatStreamOutcomeHandler
from app.services.chat.session_events import append_session_events
from app.shared.enums import ChatStreamStatus, TaskStatus


# --------------------------------------------------------------- fake session

class _ScalarResult:
    def __init__(self, value):
        self._value = value

    def scalar(self):
        return self._value


class _FakeSession:
    """Recording session double over a shared list backing store."""

    def __init__(self, *, dialect_name="postgresql", fail_on_add=False):
        self.rows: list[SessionEvent] = []
        self.batches: list[list[SessionEvent]] = []
        self.lock_calls: list[dict] = []
        self._dialect_name = dialect_name
        self._fail_on_add = fail_on_add
        self.savepoint_rollbacks = 0
        self.closed = False

    def get_bind(self):
        return SimpleNamespace(
            dialect=SimpleNamespace(name=self._dialect_name)
        )

    def execute(self, statement, params=None):
        if isinstance(statement, TextClause):
            self.lock_calls.append(params or {})
            return _ScalarResult(None)
        max_seq = max((row.seq for row in self.rows), default=0)
        return _ScalarResult(max_seq)

    def add_all(self, rows):
        rows = list(rows)
        if self._fail_on_add:
            raise RuntimeError("simulated log write failure")
        self.batches.append(rows)
        self.rows.extend(rows)

    @contextlib.contextmanager
    def begin_nested(self):
        checkpoint = len(self.rows)
        try:
            yield
        except Exception:
            del self.rows[checkpoint:]
            self.savepoint_rollbacks += 1
            raise

    def close(self):
        self.closed = True


def _event(event_type, **payload):
    return {"event_type": event_type, "payload": payload}


# --------------------------------------------------------------- append helper

def test_append_assigns_increasing_seq_across_batches():
    db = _FakeSession()
    session_id, run_id = uuid.uuid4(), uuid.uuid4()

    written = append_session_events(
        db,
        session_id=session_id,
        run_id=run_id,
        events=[_event("turn.started", a=1), _event("message.user", content="hi")],
    )
    assert written == 2
    assert [row.seq for row in db.rows] == [1, 2]
    assert all(row.session_id == session_id and row.run_id == run_id for row in db.rows)

    written = append_session_events(
        db,
        session_id=session_id,
        run_id=run_id,
        events=[_event("turn.finished", status="completed")],
    )
    assert written == 1
    assert [row.seq for row in db.rows] == [1, 2, 3]
    # PostgreSQL path: advisory lock taken once per batch, keyed by session.
    assert [c["lock_key"] for c in db.lock_calls] == [str(session_id)] * 2


def test_append_skips_advisory_lock_on_non_postgres_dialect():
    db = _FakeSession(dialect_name="sqlite")
    written = append_session_events(
        db,
        session_id=uuid.uuid4(),
        run_id=None,
        events=[_event("turn.started")],
    )
    assert written == 1
    assert db.lock_calls == []
    assert db.rows[0].seq == 1
    assert db.rows[0].payload == {}


def test_append_truncates_long_strings_and_flags_payload():
    db = _FakeSession(dialect_name="sqlite")
    append_session_events(
        db,
        session_id=uuid.uuid4(),
        run_id=None,
        events=[
            _event(
                "message.user",
                content="x" * 9000,
                args={"query": "y" * 9000},
                short="ok",
            )
        ],
    )
    payload = db.rows[0].payload
    assert len(payload["content"]) == 8000
    assert len(payload["args"]["query"]) == 8000
    assert payload["short"] == "ok"
    assert payload["truncated"] is True


def test_append_empty_batch_is_noop():
    db = _FakeSession()
    assert append_session_events(db, session_id=uuid.uuid4(), run_id=None, events=[]) == 0
    assert db.rows == [] and db.lock_calls == []


# --------------------------------------------------------------- outcome wiring

class _KeyedMessagesRepo:
    def __init__(self, by_id, update_log):
        self.by_id = by_id
        self.update_log = update_log

    def get(self, entity_id):
        return self.by_id.get(entity_id)

    def update(self, entity, values):
        self.update_log.append((entity, values))
        for key, value in values.items():
            setattr(entity, key, value)
        return entity


class _Repo:
    def __init__(self, entity):
        self.entity = entity
        self.update_calls: list[tuple[object, dict]] = []

    def get(self, _entity_id):
        return self.entity

    def update(self, entity, values):
        self.update_calls.append((entity, values))
        for key, value in values.items():
            setattr(entity, key, value)
        return entity


def _outcome_setup(monkeypatch, *, fail_on_add=False):
    db = _FakeSession(dialect_name="sqlite", fail_on_add=fail_on_add)
    user_message_id = uuid.uuid4()
    assistant_message_id = uuid.uuid4()
    run_id = uuid.uuid4()
    session_id = uuid.uuid4()

    run = SimpleNamespace(
        id=run_id, status=ChatStreamStatus.STREAMING, metadata_={}
    )
    user_message = SimpleNamespace(
        id=user_message_id, content="Câu hỏi của user", metadata_={}
    )
    assistant_message = SimpleNamespace(
        id=assistant_message_id, content="", metadata_={}
    )
    task = SimpleNamespace(id=run_id, status=TaskStatus.RUNNING, context={})
    message_updates: list = []

    runs = _Repo(run)
    tasks = _Repo(task)
    messages = _KeyedMessagesRepo(
        {user_message_id: user_message, assistant_message_id: assistant_message},
        message_updates,
    )

    class _Uow:
        def __init__(self):
            self.db = db
            self.chat_stream_runs = runs
            self.chat_messages = messages
            self.sac_tasks = tasks

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    uow = _Uow()
    monkeypatch.setattr("app.services.chat.outcome.UnitOfWork", lambda _db: uow)
    monkeypatch.setattr(
        "app.services.chat.outcome.redis_cache_service.invalidate_history",
        lambda _session_id: None,
    )
    handler = ChatStreamOutcomeHandler.__new__(ChatStreamOutcomeHandler)
    handler.session_factory = lambda: db
    handler.stream_run_repo = None  # never consulted (UoW-only writes)

    prepared = SimpleNamespace(
        run_id=run_id,
        session_id=session_id,
        user_id=uuid.uuid4(),
        project_id=uuid.uuid4(),
        user_message_id=user_message_id,
        assistant_message_id=assistant_message_id,
        sac_task_id=run_id,
        messages=[{"role": "user", "content": "prepared fallback content"}],
        followup_mode=None,
        scope_block_reason=None,
        chat_mode_policy=None,
    )
    return SimpleNamespace(
        db=db,
        handler=handler,
        prepared=prepared,
        run=run,
        assistant_message=assistant_message,
        message_updates=message_updates,
        session_id=session_id,
        run_id=run_id,
    )


_MIDDLE = [
    _event("loop.tool_step_frozen", mounted=["retrieval_query"]),
    _event("loop.round", round=1, kind="finish"),
]
_TOOL_RECORDS = [
    {
        "call_id": "call-1",
        "name": "retrieval.query",
        "args": {"query": "x"},
        "result_summary": "hit",
        "status": "completed",
    }
]


def test_mark_completed_appends_events_in_turn_order(monkeypatch):
    env = _outcome_setup(monkeypatch)

    env.handler.mark_completed(
        env.prepared,
        "Đáp án",
        10,
        5,
        0.0,
        None,
        extra_metadata={"tool_records": _TOOL_RECORDS},
        session_events=list(_MIDDLE),
    )

    rows = env.db.rows
    assert [row.event_type for row in rows] == [
        "turn.started",
        "message.user",
        "loop.tool_step_frozen",
        "loop.round",
        # middle carried no tool.call, so pairs are synthesised from the
        # sanitised tool_records before message.assistant (no duplicates).
        "tool.call",
        "tool.result",
        "message.assistant",
        "turn.finished",
    ]
    assert [row.seq for row in rows] == list(range(1, len(rows) + 1))
    assert all(row.session_id == env.session_id and row.run_id == env.run_id for row in rows)
    # User content is the persisted user row, not the prepared fallback.
    assert rows[1].payload["content"] == "Câu hỏi của user"
    assert rows[6].payload["tool_records_count"] == 1
    assert rows[7].payload["status"] == "completed"
    assert rows[7].payload["prompt_tokens"] == 10
    assert rows[7].payload["completion_tokens"] == 5
    # The chat outcome itself is untouched by the log write.
    assert env.message_updates[0][1]["content"] == "Đáp án"


def test_mark_completed_records_scope_decision_when_blocked(monkeypatch):
    env = _outcome_setup(monkeypatch)
    env.prepared.followup_mode = "scope_blocked"
    env.prepared.scope_block_reason = "out_of_scope"
    env.prepared.chat_mode_policy = "doc_creative"

    env.handler.mark_completed(
        env.prepared, "refusal", 0, 0, 0.0, None, session_events=[]
    )

    types = [row.event_type for row in env.db.rows]
    assert types == [
        "turn.started",
        "message.user",
        "scope.decision",
        "message.assistant",
        "turn.finished",
    ]
    scope_payload = env.db.rows[2].payload
    assert scope_payload["policy"] == "doc_creative"
    assert scope_payload["scope"] == "out"
    assert scope_payload["reason"] == "out_of_scope"


def test_session_event_failure_never_fails_the_settled_turn(monkeypatch):
    env = _outcome_setup(monkeypatch, fail_on_add=True)

    # Must not raise: the savepoint rolls the log append back and the
    # outcome writes (already made on the same UnitOfWork) still stand.
    env.handler.mark_completed(
        env.prepared,
        "Đáp án",
        10,
        5,
        0.0,
        None,
        session_events=list(_MIDDLE),
    )

    assert env.db.rows == []
    assert env.db.savepoint_rollbacks == 1
    assert env.message_updates[0][1]["content"] == "Đáp án"
    assert env.message_updates[0][1]["status"].value == "completed"
    assert env.run.status == ChatStreamStatus.COMPLETED


def test_legacy_mark_completed_without_session_events_writes_no_log(monkeypatch):
    env = _outcome_setup(monkeypatch)

    env.handler.mark_completed(env.prepared, "Đáp án", 10, 5, 0.0, None)

    assert env.db.rows == []
    assert env.db.batches == []


# --------------------------------------------------------------- endpoint

_DDL = [
    """CREATE TABLE chat_sessions (
        id CHAR(32) PRIMARY KEY, user_id CHAR(32) NOT NULL,
        project_id CHAR(32) NOT NULL, title VARCHAR(255),
        llm_key_id CHAR(32), created_at DATETIME NOT NULL,
        updated_at DATETIME NOT NULL, is_deleted BOOLEAN NOT NULL,
        deleted_at DATETIME, metadata_ JSON NOT NULL)""",
    """CREATE TABLE session_events (
        id CHAR(32) PRIMARY KEY, session_id CHAR(32) NOT NULL,
        run_id CHAR(32), seq INTEGER NOT NULL, event_type VARCHAR(64) NOT NULL,
        payload JSON NOT NULL, schema_version INTEGER NOT NULL,
        created_at DATETIME NOT NULL, UNIQUE(session_id, seq))""",
    """CREATE TABLE session_event_archives (
        id CHAR(32) PRIMARY KEY, session_id CHAR(32) NOT NULL,
        archive_key VARCHAR(512) NOT NULL UNIQUE, storage_backend VARCHAR(32) NOT NULL,
        sha256 VARCHAR(64) NOT NULL, bytes INTEGER NOT NULL,
        event_count INTEGER NOT NULL, seq_from INTEGER NOT NULL,
        seq_to INTEGER NOT NULL, archived_at DATETIME NOT NULL,
        status VARCHAR(32) NOT NULL, created_at DATETIME NOT NULL,
        updated_at DATETIME NOT NULL, UNIQUE(session_id, seq_from, seq_to))""",
]


@pytest.fixture()
def _event_db():
    engine = create_engine("sqlite://")
    with engine.begin() as conn:
        for ddl in _DDL:
            conn.execute(text(ddl))
    db = Session(engine)
    yield db
    db.close()


def _seed(db, *, user_id, session_id, rows):
    now = datetime.now(timezone.utc)
    db.add(
        ChatSession(
            id=session_id,
            user_id=user_id,
            project_id=uuid.uuid4(),
            title="t",
            created_at=now,
            updated_at=now,
            is_deleted=False,
            metadata_={},
        )
    )
    for seq, event_type, run_id in rows:
        db.add(
            SessionEvent(
                id=uuid.uuid4(),
                session_id=session_id,
                run_id=run_id,
                seq=seq,
                event_type=event_type,
                payload={"seq": seq},
                schema_version=1,
                created_at=now,
            )
        )
    db.commit()


def test_list_session_events_order_filters_and_ownership(_event_db):
    owner_id = uuid.uuid4()
    session_id = uuid.uuid4()
    run_a, run_b = uuid.uuid4(), uuid.uuid4()
    _seed(
        _event_db,
        user_id=owner_id,
        session_id=session_id,
        rows=[
            (1, "turn.started", run_a),
            (2, "message.user", run_a),
            (3, "turn.finished", run_b),
            (4, "message.assistant", run_b),
        ],
    )
    owner = SimpleNamespace(id=owner_id)

    out = list_events_handler(session_id, current_user=owner, db=_event_db)
    assert out["session_id"] == session_id
    assert [e["seq"] for e in out["events"]] == [1, 2, 3, 4]

    out = list_events_handler(
        session_id, current_user=owner, db=_event_db, after_seq=2
    )
    assert [e["seq"] for e in out["events"]] == [3, 4]

    out = list_events_handler(
        session_id, current_user=owner, db=_event_db, run_id=run_b
    )
    assert [e["seq"] for e in out["events"]] == [3, 4]
    assert all(e["run_id"] == run_b for e in out["events"])

    out = list_events_handler(
        session_id, current_user=owner, db=_event_db, limit=2
    )
    assert [e["seq"] for e in out["events"]] == [1, 2]

    # Another user gets a 404 and no event data leaks.
    with pytest.raises(HTTPException) as excinfo:
        list_events_handler(
            session_id,
            current_user=SimpleNamespace(id=uuid.uuid4()),
            db=_event_db,
        )
    assert excinfo.value.status_code == 404


def test_list_session_events_rehydrates_archives_and_merges_hot_rows(
    _event_db, monkeypatch, tmp_path
):
    from app.config.settings import settings

    owner_id = uuid.uuid4()
    session_id = uuid.uuid4()
    _seed(
        _event_db,
        user_id=owner_id,
        session_id=session_id,
        rows=[
            (1, "message.user", None),
            (2, "message.assistant", None),
        ],
    )
    old = datetime.now(timezone.utc) - timedelta(days=200)
    for row in _event_db.query(SessionEvent).filter(
        SessionEvent.session_id == session_id
    ):
        row.created_at = old
        if row.seq == 1:
            row.payload = {"message_id": "u1", "content": "old question"}
        else:
            row.payload = {"message_id": "a1", "content": "old answer"}
    _event_db.commit()

    monkeypatch.setattr(settings, "SESSION_EVENT_ARCHIVE_ROOT", str(tmp_path))
    archive_cold_sessions(
        _event_db,
        cold_after_days=90,
        storage=LocalArchiveStorage(tmp_path),
        now=datetime.now(timezone.utc),
    )
    hot = SessionEvent(
        id=uuid.uuid4(),
        session_id=session_id,
        run_id=None,
        seq=3,
        event_type="message.user",
        payload={"message_id": "u2", "content": "new question"},
        schema_version=1,
        created_at=datetime.now(timezone.utc),
    )
    _event_db.add(hot)
    _event_db.commit()

    result = list_events_handler(
        session_id,
        current_user=SimpleNamespace(id=owner_id),
        db=_event_db,
        limit=10,
    )

    assert [event["seq"] for event in result["events"]] == [1, 2, 3]
    assert result["events"][0]["payload"]["content"] == "old question"
    assert result["events"][1]["payload"]["content"] == "old answer"
    assert result["events"][2]["payload"]["content"] == "new question"
