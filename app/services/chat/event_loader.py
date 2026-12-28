"""Database and cold-archive loaders for session events."""
from __future__ import annotations

from typing import Any

from app.core.logger import service_boundary
from app.repositories.session_event import SessionEventRepository
from app.repositories.session_event_archive import SessionEventArchiveRepository
from app.services.chat.event_projection import PROJECTOR_EVENT_TYPES
from app.services.chat.session_event_lifecycle import load_archived_session_events


def _event_as_dict(row: Any) -> dict[str, Any]:
    if isinstance(row, dict):
        return {
            "event_type": str(row.get("event_type") or ""),
            "payload": row.get("payload") or {},
            "run_id": row.get("run_id"),
            "seq": row.get("seq"),
            "created_at": row.get("created_at"),
        }
    return {
        "event_type": row.event_type,
        "payload": row.payload or {},
        "run_id": getattr(row, "run_id", None),
        "seq": row.seq,
        "created_at": getattr(row, "created_at", None),
    }


def _archived_events(
    db: Any,
    session_id: Any,
    *,
    after_seq: int | None = None,
    storage: Any | None = None,
) -> list[dict[str, Any]]:
    archives = SessionEventArchiveRepository(db).list_complete_for_session(
        session_id, after_seq=after_seq
    )
    events: list[dict[str, Any]] = []
    for archive in archives:
        events.extend(
            load_archived_session_events(archive, storage=storage)
        )
    return events


def _event_seq(event: Any) -> int | None:
    raw = event.get("seq") if isinstance(event, dict) else getattr(event, "seq", None)
    return int(raw) if isinstance(raw, (int, float)) else None


def _event_payload(event: Any) -> dict[str, Any]:
    raw = event.get("payload") if isinstance(event, dict) else getattr(event, "payload", None)
    return raw if isinstance(raw, dict) else {}


def _event_type(event: Any) -> str:
    raw = event.get("event_type") if isinstance(event, dict) else getattr(event, "event_type", "")
    return str(raw or "")


def _event_is_archived_stub(event: Any) -> bool:
    payload = _event_payload(event)
    return bool(payload.get("archived"))


@service_boundary("Load Recent Session Events")
def load_recent_session_events(
    db: Any,
    session_id: Any,
    *,
    limit: int = 600,
    branch_message_ids: list[Any] | None = None,
    storage: Any | None = None,
) -> list[dict[str, Any]]:
    """Most recent projector-relevant events of a session, ascending by seq.

    ``limit`` bounds the read; the newest events win, so a long session still
    projects its recent tail. Returned as plain dicts so they can travel
    through ``PreparedChatStream``/run values.
    """
    if branch_message_ids is not None:
        event_repository = SessionEventRepository(db)
        branch: list[str] = []
        seen_branch: set[str] = set()
        for raw in branch_message_ids or []:
            text = str(raw or "")
            if text and text not in seen_branch:
                seen_branch.add(text)
                branch.append(text)
        if not branch:
            return []
        archived_events = _archived_events(db, session_id, storage=storage)
        by_seq: dict[Any, Any] = {}

        def _collect(rows: Any) -> None:
            for row in rows or []:
                seq = _event_seq(row)
                key = seq if seq is not None else id(row)
                previous = by_seq.get(key)
                if previous is not None and not _event_is_archived_stub(previous):
                    if _event_is_archived_stub(row):
                        continue
                by_seq[key] = row

        message_rows = event_repository.list_branch_messages(session_id, branch)
        _collect(message_rows)
        archived_message_rows = [
            event for event in archived_events
            if _event_type(event) in ("message.user", "message.assistant")
            and str(_event_payload(event).get("message_id") or "") in seen_branch
        ]
        message_rows.extend(archived_message_rows)
        _collect(archived_message_rows)
        run_ids: list[Any] = []
        seen_runs: set[str] = set()
        for row in message_rows:
            run_id = row.get("run_id") if isinstance(row, dict) else getattr(row, "run_id", None)
            if run_id and str(run_id) not in seen_runs:
                seen_runs.add(str(run_id))
                run_ids.append(run_id)
        _branch_side_types = (
            "tool.call", "tool.result", "tool.dispatch",
            "history.checkpoint", "checkpoint.created",
            "compaction.checkpoint", "message.system",
        )
        if run_ids:
            _collect(event_repository.list_for_runs(
                session_id, run_ids, _branch_side_types
            ))
        for event in archived_events:
            event_type = _event_type(event)
            payload = _event_payload(event)
            run_id = str(event.get("run_id") or "")
            seq = _event_seq(event)
            is_run_event = event_type in _branch_side_types and run_id in seen_runs
            is_checkpoint = (
                event_type in ("history.checkpoint", "checkpoint.created", "compaction.checkpoint")
                and str(payload.get("covered_through_id") or "") in seen_branch
            )
            is_runless_side_event = (
                event_type in _branch_side_types
                and not run_id
                and bool(message_rows)
                and seq is not None
                and min((_event_seq(row) or 0) for row in message_rows)
                <= seq
                <= max((_event_seq(row) or 0) for row in message_rows)
            )
            if is_run_event or is_checkpoint or is_runless_side_event:
                _collect([event])
        _collect(event_repository.list_checkpoints_for_messages(session_id, branch))
        if message_rows:
            seqs = [
                _event_seq(row)
                for row in message_rows
                if _event_seq(row) is not None
            ]
            if seqs:
                _collect(event_repository.list_runless_events_between(
                    session_id,
                    seq_from=min(seqs),
                    seq_to=max(seqs),
                    event_types=_branch_side_types,
                ))
        rows = sorted(
            by_seq.values(),
            key=lambda row: _event_seq(row) or 0,
        )
        cap = max(1, int(limit or 600))
        if len(rows) > cap:
            rows = rows[-cap:]
        return [_event_as_dict(row) for row in rows]
    rows = SessionEventRepository(db).list_recent_projector_events(
        session_id, event_types=PROJECTOR_EVENT_TYPES, limit=limit
    )
    archived_events = _archived_events(db, session_id, storage=storage)
    by_seq: dict[int, Any] = {}
    for row in [*archived_events, *reversed(rows)]:
        if _event_type(row) not in PROJECTOR_EVENT_TYPES:
            continue
        seq = _event_seq(row)
        if seq is None:
            continue
        previous = by_seq.get(seq)
        if previous is not None and not _event_is_archived_stub(previous):
            if _event_is_archived_stub(row):
                continue
        by_seq[seq] = row
    latest = sorted(by_seq.values(), key=lambda event: _event_seq(event) or 0)[-max(1, int(limit)):]
    return [_event_as_dict(row) for row in latest]


@service_boundary("List Session Events With Archives")
def list_session_events_with_archives(
    db: Any,
    session_id: Any,
    *,
    run_id: Any = None,
    after_seq: int = 0,
    limit: int = 200,
    storage: Any | None = None,
) -> list[dict[str, Any]]:
    """Return one seq-ordered page across hot rows and verified archives."""
    hot_rows = SessionEventRepository(db).list_after_seq(
        session_id,
        after_seq=int(after_seq or 0),
        run_id=run_id,
        limit=int(limit),
        include_archived_stubs=False,
    )
    archived_events = _archived_events(
        db, session_id, after_seq=int(after_seq or 0), storage=storage
    )
    by_seq: dict[int, dict[str, Any]] = {}
    for event in archived_events:
        seq = _event_seq(event)
        if seq is None or seq <= int(after_seq or 0):
            continue
        if run_id is not None and str(event.get("run_id") or "") != str(run_id):
            continue
        by_seq[seq] = event
    for row in hot_rows:
        seq = _event_seq(row)
        if seq is not None and seq not in by_seq:
            by_seq[seq] = _event_as_dict(row)
    ordered = [by_seq[seq] for seq in sorted(by_seq)[:max(1, int(limit))]]
    return [_event_as_dict(event) for event in ordered]
