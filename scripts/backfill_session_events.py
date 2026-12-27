"""Backfill session_events from existing chat_messages (phase A).

For every session whose messages predate the event log, synthesises the
minimal event stream the phase-A projector needs to rebuild the same
conversation: per turn ``turn.started`` / ``message.user`` (with the
tool.call/tool.result pairs rebuilt from the assistant message's stored
``tool_records``) / ``message.assistant`` / ``turn.finished``, all marked
``"backfilled": true``. Messages that already have a ``message.user`` /
``message.assistant`` event (with string content) are skipped, so
re-running is idempotent per session.

Usage (from ``backend/``)::

    .venv\\Scripts\\python.exe scripts/backfill_session_events.py --dry-run
    .venv\\Scripts\\python.exe scripts/backfill_session_events.py --limit-sessions 10

Writes use schema_version 2 payloads (like the realtime log) so long
stored contents are not cut at the v1 8000-char sanitizer ceiling.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sqlalchemy import distinct, select  # noqa: E402

from app.core.database import SessionLocal  # noqa: E402
from app.models.chat_message import ChatMessage  # noqa: E402
from app.models.session_event import SessionEvent  # noqa: E402
from app.services.chat.session_events import append_session_events  # noqa: E402
from app.shared.enums import MessageRole, MessageStatus  # noqa: E402


def _role_value(message: Any) -> str:
    role = getattr(message, "role", None)
    return str(getattr(role, "value", role) or "").strip().lower()


def _status_value(message: Any) -> str:
    status = getattr(message, "status", None)
    # Rows without a status (test doubles) count as completed history.
    return str(getattr(status, "value", status) or MessageStatus.COMPLETED.value)


def _is_usable(message: Any) -> bool:
    """Messages the legacy projector would replay: completed user/assistant
    turns, plus a FAILED assistant (the interrupted anchor)."""
    role = _role_value(message)
    if role not in (MessageRole.USER.value, MessageRole.ASSISTANT.value):
        return False
    if getattr(message, "is_deleted", False):
        return False
    status = _status_value(message)
    if status == MessageStatus.COMPLETED.value:
        return True
    return role == MessageRole.ASSISTANT.value and status == MessageStatus.FAILED.value


def _tool_records(message: Any) -> list[dict[str, Any]]:
    metadata = getattr(message, "metadata_", None)
    if not isinstance(metadata, dict):
        return []
    raw_records = metadata.get("tool_records")
    if not isinstance(raw_records, list):
        return []
    records: list[dict[str, Any]] = []
    for raw in raw_records:
        if not isinstance(raw, dict):
            continue
        call_id = str(raw.get("call_id") or "").strip()
        name = str(raw.get("name") or "").strip()
        if not call_id or not name:
            continue
        records.append(
            {
                "call_id": call_id,
                "name": name,
                "args": raw.get("args") if isinstance(raw.get("args"), dict) else {},
                "result_summary": str(raw.get("result_summary") or "")[:4000],
                "status": str(raw.get("status") or "completed"),
            }
        )
    return records


def _group_turns(messages: list[Any]) -> list[list[Any]]:
    """Group a chronological message list into user(+assistant) turns.

    A lone assistant (its user already evented or missing) forms its own
    turn; consecutive users stay separate turns.
    """
    turns: list[list[Any]] = []
    for message in messages:
        if (
            _role_value(message) == MessageRole.ASSISTANT.value
            and turns
            and turns[-1]
            and _role_value(turns[-1][-1]) == MessageRole.USER.value
            and len(turns[-1]) == 1
        ):
            turns[-1].append(message)
        else:
            turns.append([message])
    return turns


def build_backfill_events(
    messages: list[Any],
    existing_message_ids: set[str] | frozenset[str] = frozenset(),
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Minimal projector-sufficient events for ``messages`` not yet logged.

    Returns ``(events, stats)`` where stats counts created ``messages``,
    ``skipped_existing`` messages, and total ``events``. Pure: callers
    own ordering (chronological in) and persistence.
    """
    existing = {str(mid) for mid in (existing_message_ids or ())}
    usable = [m for m in messages if _is_usable(m)]
    events: list[dict[str, Any]] = []
    created_messages = 0
    skipped_existing = 0

    def _event(event_type: str, payload: dict[str, Any]) -> None:
        events.append(
            {
                "event_type": event_type,
                "schema_version": 2,
                "payload": payload,
            }
        )

    for turn in _group_turns(usable):
        user = turn[0] if _role_value(turn[0]) == MessageRole.USER.value else None
        assistant = next(
            (m for m in turn if _role_value(m) == MessageRole.ASSISTANT.value),
            None,
        )
        turn_messages = [m for m in (user, assistant) if m is not None]
        missing = [m for m in turn_messages if str(m.id) not in existing]
        skipped_existing += len(turn_messages) - len(missing)
        if not missing:
            continue
        created_messages += len(missing)

        # Full turn bracketing only when nothing of this turn is logged
        # yet; a partially-logged turn just gains its missing messages.
        full_turn = len(missing) == len(turn_messages)
        if full_turn:
            _event(
                "turn.started",
                {
                    "user_message_id": str(user.id) if user is not None else None,
                    "assistant_message_id": str(assistant.id) if assistant is not None else None,
                    "backfilled": True,
                },
            )
        if user is not None and str(user.id) not in existing:
            _event(
                "message.user",
                {
                    "message_id": str(user.id),
                    "parent_message_id": (
                        str(user.parent_id)
                        if getattr(user, "parent_id", None) else None
                    ),
                    "content": getattr(user, "content", "") or "",
                    "backfilled": True,
                },
            )
        if assistant is not None and str(assistant.id) not in existing:
            for record in _tool_records(assistant):
                _event(
                    "tool.call",
                    {
                        "call_id": record["call_id"],
                        "name": record["name"],
                        "args": record["args"],
                        "backfilled": True,
                    },
                )
                _event(
                    "tool.result",
                    {
                        "call_id": record["call_id"],
                        "name": record["name"],
                        "status": record["status"],
                        "result_summary": record["result_summary"],
                        "backfilled": True,
                    },
                )
            _event(
                "message.assistant",
                {
                    "message_id": str(assistant.id),
                    "parent_message_id": (
                        str(assistant.parent_id)
                        if getattr(assistant, "parent_id", None)
                        else (str(user.id) if user is not None else None)
                    ),
                    "content": getattr(assistant, "content", "") or "",
                    "tool_records_count": len(_tool_records(assistant)),
                    "backfilled": True,
                },
            )
        if full_turn:
            status = (
                "completed"
                if assistant is not None
                and _status_value(assistant) == MessageStatus.COMPLETED.value
                else "failed"
                if assistant is not None
                else "incomplete"
            )
            _event(
                "turn.finished",
                {"status": status, "backfilled": True},
            )

    stats = {
        "messages": created_messages,
        "skipped_existing": skipped_existing,
        "events": len(events),
    }
    return events, stats


def backfill_one_session(
    session_id: Any,
    messages: list[Any],
    existing_message_ids: set[str] | frozenset[str],
    *,
    dry_run: bool = False,
    append_fn: Callable[[Any, list[dict[str, Any]]], Any] | None = None,
) -> dict[str, int]:
    """Build + (unless dry-run) append one session's missing events."""
    events, stats = build_backfill_events(messages, existing_message_ids)
    if events and not dry_run:
        if append_fn is None:
            raise ValueError("append_fn is required when dry_run is False")
        append_fn(session_id, events)
    stats["sessions_backfilled"] = 1 if stats["messages"] else 0
    return stats


def _existing_message_ids(db: Any, session_id: Any) -> set[str]:
    existing: set[str] = set()
    for event in db.scalars(
        select(SessionEvent).where(SessionEvent.session_id == session_id)
    ):
        if event.event_type in ("message.user", "message.assistant"):
            payload = event.payload or {}
            if isinstance(payload.get("content"), str) and payload.get("message_id"):
                existing.add(str(payload["message_id"]))
    return existing


def _order_by_branch(messages: list[Any]) -> list[Any]:
    """Order messages along their ``parent_id`` chain.

    ``created_at`` alone is not the conversation order: an assistant row
    can carry an earlier timestamp than its user parent (clock skew on
    insert), which used to backfill events with user/assistant swapped.
    Roots (and orphans whose parent is not in the set) come first by
    created_at; children follow their parent recursively.
    """
    by_id = {m.id: m for m in messages}
    children: dict[Any, list[Any]] = {}
    roots: list[Any] = []
    for message in messages:
        parent_id = getattr(message, "parent_id", None)
        if parent_id is not None and parent_id in by_id:
            children.setdefault(parent_id, []).append(message)
        else:
            roots.append(message)

    def _sort_key(m: Any) -> Any:
        return (getattr(m, "created_at", None), str(getattr(m, "id", "")))

    ordered: list[Any] = []
    seen: set[Any] = set()

    def _walk(node: Any) -> None:
        if node.id in seen:
            return
        seen.add(node.id)
        ordered.append(node)
        for child in sorted(children.get(node.id, []), key=_sort_key):
            _walk(child)

    for root in sorted(roots, key=_sort_key):
        _walk(root)
    for message in messages:
        if message.id not in seen:
            ordered.append(message)
    return ordered


def _load_messages(db: Any, session_id: Any) -> list[Any]:
    rows = list(
        db.scalars(
            select(ChatMessage)
            .where(
                ChatMessage.session_id == session_id,
                ChatMessage.is_deleted.is_(False),
            )
            .order_by(ChatMessage.created_at, ChatMessage.id)
        ).all()
    )
    return _order_by_branch(rows)


def backfill_sessions(
    db: Any,
    *,
    dry_run: bool = False,
    limit_sessions: int | None = None,
) -> dict[str, int]:
    """Backfill existing sessions in ``db``; commits per session."""
    stmt = (
        select(distinct(ChatMessage.session_id))
        .where(ChatMessage.is_deleted.is_(False))
        .order_by(ChatMessage.session_id)
    )
    if limit_sessions:
        stmt = stmt.limit(int(limit_sessions))
    session_ids = list(db.scalars(stmt).all())

    totals = {
        "scanned": 0,
        "sessions_backfilled": 0,
        "skipped_existing": 0,
        "messages": 0,
        "events": 0,
    }
    for session_id in session_ids:
        totals["scanned"] += 1
        messages = _load_messages(db, session_id)
        existing = _existing_message_ids(db, session_id)

        def _append(sid: Any, evts: list[dict[str, Any]]) -> None:
            append_session_events(db, session_id=sid, run_id=None, events=evts)

        stats = backfill_one_session(
            session_id, messages, existing, dry_run=dry_run, append_fn=_append
        )
        if not dry_run and stats["events"]:
            db.commit()
        for key in ("sessions_backfilled", "skipped_existing", "messages", "events"):
            totals[key] += stats[key]
    return totals


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report counts without writing any events",
    )
    parser.add_argument(
        "--limit-sessions",
        type=int,
        default=None,
        help="Only scan this many sessions (oldest session_id order)",
    )
    args = parser.parse_args(argv)

    with SessionLocal() as db:
        totals = backfill_sessions(
            db, dry_run=args.dry_run, limit_sessions=args.limit_sessions
        )
    prefix = "[dry-run] " if args.dry_run else ""
    print(
        f"{prefix}scanned={totals['scanned']} "
        f"sessions_backfilled={totals['sessions_backfilled']} "
        f"skipped_existing={totals['skipped_existing']} "
        f"messages={totals['messages']} events={totals['events']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
