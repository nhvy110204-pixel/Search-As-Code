"""Durable append-only session event log (v1, shadow).

Written alongside ``chat_messages`` at chat-settle time; nothing reads it
back for projection yet (docs/normal-free-loop-pattern.md §6). The caller
owns the transaction: :func:`append_session_events` never commits, so a
failed append rolls back (or savepoint-rolls-back) together with the
caller's outcome write — see ``ChatStreamOutcomeHandler._update_outcome``.
"""

from __future__ import annotations

import logging
import uuid
from collections import Counter
import json
from typing import Any

from sqlalchemy import func, select, text

from app.models.session_event import SessionEvent

logger = logging.getLogger(__name__)


def event_fingerprint(event_type: str, payload: dict[str, Any]) -> tuple[str, str]:
    """Compare settled events with their already committed realtime copies."""
    return event_type, json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)


def missing_session_events(existing: list[Any], events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    counts = Counter(event_fingerprint(row.event_type, row.payload) for row in existing)
    missing = []
    for event in events:
        key = event_fingerprint(str(event.get("event_type") or ""), event.get("payload") or {})
        if counts[key]:
            counts[key] -= 1
        else:
            missing.append(event)
    return missing


class RealtimeSessionEvents:
    """Commit individual loop milestones independently of the turn outcome."""

    def __init__(self, session_factory: Any, session_id: uuid.UUID, run_id: uuid.UUID):
        self.session_factory = session_factory
        self.session_id = session_id
        self.run_id = run_id

    def append(self, events: list[dict[str, Any]]) -> bool:
        db = self.session_factory()
        try:
            append_session_events(
                db, session_id=self.session_id, run_id=self.run_id,
                events=[{**event, "schema_version": 2} for event in events],
            )
            db.commit()
            from app.observability.metrics import SESSION_EVENT_WRITES_TOTAL

            SESSION_EVENT_WRITES_TOTAL.labels(path="realtime", result="success").inc()
            return True
        except Exception:
            db.rollback()
            from app.observability.metrics import SESSION_EVENT_WRITES_TOTAL

            SESSION_EVENT_WRITES_TOTAL.labels(path="realtime", result="failure").inc()
            logger.exception("Realtime session event write failed run_id=%s", self.run_id)
            return False
        finally:
            db.close()


class LoopEventBuffer(list):
    """Keep the legacy in-memory list while committing each new milestone."""

    def __init__(self, sink: RealtimeSessionEvents, head: list[dict[str, Any]]):
        super().__init__()
        self.sink = sink
        self.head = head
        self.started = False
        self.failed = False

    def append(self, event: dict[str, Any]) -> None:
        super().append(event)
        if self.failed:
            return
        if not self.started:
            self.started = self.sink.append([*self.head, event])
            self.failed = not self.started
        else:
            self.failed = not self.sink.append([event])


def settle_open_tool_calls(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Close incomplete calls conservatively when a turn settles."""
    pending: dict[str, dict[str, Any]] = {}
    dispatched: set[str] = set()
    for event in events:
        payload = event.get("payload") or {}
        call_id = str(payload.get("call_id") or "")
        if not call_id:
            continue
        if event.get("event_type") == "tool.call":
            pending[call_id] = payload
        elif event.get("event_type") == "tool.dispatch":
            dispatched.add(call_id)
        elif event.get("event_type") == "tool.result":
            pending.pop(call_id, None)
    return [
        {
            "event_type": "tool.result",
            "payload": {
                "call_id": call_id, "name": call.get("name"), "synthetic": True,
                "status": "TOOL_OUTCOME_UNKNOWN" if call_id in dispatched else "ABORTED_BEFORE_DISPATCH",
            },
        }
        for call_id, call in pending.items()
    ]

#: Hard ceiling for any single string stored in an event payload, and for
#: the recursion depth of the payload sanitizer (payloads are flat-ish
#: records: scalars, short lists, one level of tool args).
MAX_PAYLOAD_STRING_CHARS = 8000
_MAX_SANITIZE_DEPTH = 5

_BASIC_TYPES = (str, int, float, bool, type(None))


def _sanitize_value(value: Any, depth: int, state: dict[str, bool]) -> Any:
    """Truncate long strings (flagging ``state['truncated']``), shallowly.

    Depth is capped so a pathological nested payload cannot recurse
    unboundedly; anything deeper, and any non-JSON-native scalar, is
    stringified (also truncated) — the log must stay JSONB-storable.
    """
    if isinstance(value, str):
        if len(value) > MAX_PAYLOAD_STRING_CHARS:
            state["truncated"] = True
            return value[:MAX_PAYLOAD_STRING_CHARS]
        return value
    if isinstance(value, dict):
        if depth >= _MAX_SANITIZE_DEPTH:
            text_value = str(value)
            if len(text_value) > MAX_PAYLOAD_STRING_CHARS:
                state["truncated"] = True
                text_value = text_value[:MAX_PAYLOAD_STRING_CHARS]
            return text_value
        return {
            str(key): _sanitize_value(item, depth + 1, state)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        if depth >= _MAX_SANITIZE_DEPTH:
            text_value = str(value)
            if len(text_value) > MAX_PAYLOAD_STRING_CHARS:
                state["truncated"] = True
                text_value = text_value[:MAX_PAYLOAD_STRING_CHARS]
            return text_value
        return [_sanitize_value(item, depth + 1, state) for item in value]
    if isinstance(value, _BASIC_TYPES):
        return value
    # UUIDs, enums, datetimes and other objects: store their string form.
    text_value = str(value)
    if len(text_value) > MAX_PAYLOAD_STRING_CHARS:
        state["truncated"] = True
        text_value = text_value[:MAX_PAYLOAD_STRING_CHARS]
    return text_value


def sanitize_payload(payload: dict[str, Any] | None) -> dict[str, Any]:
    """Return a JSONB-safe copy of ``payload`` with long strings cut.

    If anything was truncated the top-level payload gains
    ``truncated: true`` so readers can tell the stored text is incomplete.
    """
    state = {"truncated": False}
    cleaned = _sanitize_value(dict(payload or {}), 0, state)
    if state["truncated"]:
        cleaned["truncated"] = True
    return cleaned


def _dialect_name(db: Any) -> str | None:
    """Best-effort dialect name for a Session/session-like object."""
    bind = None
    get_bind = getattr(db, "get_bind", None)
    if callable(get_bind):
        try:
            bind = get_bind()
        except Exception:
            bind = None
    if bind is None:
        bind = getattr(db, "bind", None)
    if bind is None:
        return getattr(db, "dialect_name", None)
    dialect = getattr(bind, "dialect", None)
    return getattr(dialect, "name", None) if dialect is not None else None


def append_session_events(
    db: Any,
    *,
    session_id: uuid.UUID,
    run_id: uuid.UUID | None,
    events: list[dict[str, Any]],
) -> int:
    """Append ``events`` to the session log inside the caller's transaction.

    Each event is ``{"event_type": str, "payload": {...}}`` (an optional
    per-event ``schema_version`` is honoured). On PostgreSQL the per-session
    ``seq`` allocation is serialised with a transaction-scoped advisory
    lock keyed by session id, so concurrent settles of the same session
    cannot race ``MAX(seq)+1`` into the unique constraint; other dialects
    fall back to plain ``MAX(seq)+1``. Never commits — the caller owns the
    transaction — and never swallows DB errors.
    """
    if not events:
        return 0

    if _dialect_name(db) == "postgresql":
        db.execute(
            text("SELECT pg_advisory_xact_lock(hashtext(:lock_key)::bigint)"),
            {"lock_key": str(session_id)},
        )

    max_seq = db.execute(
        select(func.coalesce(func.max(SessionEvent.seq), 0)).where(
            SessionEvent.session_id == session_id
        )
    ).scalar()
    next_seq = int(max_seq or 0)

    rows: list[SessionEvent] = []
    for event in events:
        next_seq += 1
        rows.append(
            SessionEvent(
                session_id=session_id,
                run_id=run_id,
                seq=next_seq,
                event_type=str(event.get("event_type") or "")[:64],
                payload=(
                    json.loads(json.dumps(event.get("payload") or {}, default=str, ensure_ascii=False))
                    if int(event.get("schema_version") or 1) == 2
                    else sanitize_payload(event.get("payload") or {})
                ),
                schema_version=int(event.get("schema_version") or 1),
            )
        )
    db.add_all(rows)
    return len(rows)


def list_session_events(
    db: Any,
    *,
    session_id: uuid.UUID,
    run_id: uuid.UUID | None = None,
    after_seq: int = 0,
    limit: int = 200,
) -> list[SessionEvent]:
    """Events of one session with ``seq > after_seq``, ascending."""
    stmt = (
        select(SessionEvent)
        .where(SessionEvent.session_id == session_id)
        .where(SessionEvent.seq > int(after_seq or 0))
        .order_by(SessionEvent.seq.asc())
        .limit(int(limit))
    )
    if run_id is not None:
        stmt = stmt.where(SessionEvent.run_id == run_id)
    return list(db.execute(stmt).scalars().all())
