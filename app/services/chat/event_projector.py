"""Shadow projection of completed conversation messages from session events."""
from __future__ import annotations

from typing import Any

from sqlalchemy import select

from app.core.logger import service_boundary
from app.models.session_event import SessionEvent
from app.repositories.session_event import SessionEventRepository
from app.repositories.session_event_archive import SessionEventArchiveRepository
from app.services.chat.session_event_lifecycle import load_archived_session_events


def project_event_messages(events: list[Any], branch_ids: list[str]) -> list[dict[str, str]] | None:
    """Return None for incomplete/legacy logs so callers retain the current history."""
    by_id: dict[str, dict[str, str]] = {}
    for event in events:
        payload = event.payload or {}
        if event.event_type == "message.user":
            role = "user"
        elif event.event_type == "message.assistant":
            role = "assistant"
        else:
            continue
        message_id = str(payload.get("message_id") or "")
        content = payload.get("content")
        if message_id and isinstance(content, str) and not payload.get("truncated"):
            by_id[message_id] = {"role": role, "content": content}
    if any(message_id not in by_id for message_id in branch_ids):
        return None
    return [by_id[message_id] for message_id in branch_ids]


def shadow_compare(db: Any, session_id: Any, history: list[Any]) -> str:
    """Compare messages and tool metadata on the selected branch."""
    ids = [str(message.id) for message in history]
    if not ids:
        return "empty"
    events = list(db.execute(
        select(SessionEvent).where(
            SessionEvent.session_id == session_id,
            SessionEvent.event_type.in_(["message.user", "message.assistant"]),
            SessionEvent.payload["message_id"].as_string().in_(ids),
        ).order_by(SessionEvent.seq)
    ).scalars())
    projected = project_event_messages(events, ids)
    if projected is None:
        return "incomplete"
    from app.services.chat.preparer import ChatStreamPreparer

    assistant_runs = {
        str(event.payload.get("message_id")): event.run_id
        for event in events if event.event_type == "message.assistant" and event.run_id
    }
    run_ids = list(assistant_runs.values())
    details = list(db.scalars(select(SessionEvent).where(
        SessionEvent.session_id == session_id,
        SessionEvent.run_id.in_(run_ids),
        SessionEvent.event_type.in_(["tool.call", "tool.result", "loop.tool_step_frozen"]),
    ).order_by(SessionEvent.seq))) if run_ids else []
    records: dict[Any, dict[str, dict]] = {}
    orders: dict[Any, list] = {}
    for event in details:
        payload = event.payload or {}
        if event.event_type == "loop.tool_step_frozen":
            orders[event.run_id] = payload.get("tool_order") or []
        else:
            call_id = str(payload.get("call_id") or "")
            if not call_id:
                continue
            record = records.setdefault(event.run_id, {}).setdefault(call_id, {})
            record.update(payload)

    assistant_payloads = {
        str(event.payload.get("message_id")): event.payload
        for event in events if event.event_type == "message.assistant"
    }
    for message, entry in zip(history, projected):
        if entry["role"] != "assistant":
            if entry != {"role": getattr(message.role, "value", message.role), "content": message.content or ""}:
                return "mismatch"
            continue
        run_id = assistant_runs.get(str(message.id))
        actual_records = [
            {"call_id": r.get("call_id"), "name": r.get("name"),
             "args": r.get("args") or {}, "status": r.get("status") or "completed",
             "result_summary": str(r.get("result_summary") or "")[:4000]}
            for r in records.get(run_id, {}).values()
        ]
        expected_records = ChatStreamPreparer._tool_records_metadata(message)
        expected_order = ChatStreamPreparer._tool_order_metadata(message)
        expected_citations = ChatStreamPreparer._validated_citation_metadata(message)
        if (entry["content"] != (message.content or "")
            or actual_records != expected_records
            or orders.get(run_id, []) != expected_order
            or (assistant_payloads.get(str(message.id)) or {}).get("citations", []) != expected_citations):
            return "mismatch"
    return "match"


# ---------------------------------------------------------------------------
# Phase A projector: session events -> LangChain messages for the free loop.
#
# This is the projector the shadow-compare (and, behind
# HISTORY_EVENT_PROJECTOR_ENABLED, the eventual cutover) uses. It mirrors
# ``project_tool_history`` (app/services/agent/tools/tool_calling.py) as
# closely as the log allows:
#   * one assistant turn = one AIMessage carrying every tool call of that
#     turn, followed by one ToolMessage per call (native routes only;
#     non-native routes drop the pairs and keep only the text, like the
#     legacy projector);
#   * tool args are normalised through the same ``_args_summary`` the
#     stored ``tool_records`` went through, and result text is capped at
#     the same 4000 chars, so the comparison target is exactly what the
#     legacy projector replays today;
#   * a call whose result never landed (cancelled mid-flight) is closed
#     synthetically exactly like settlement: ``TOOL_OUTCOME_UNKNOWN``
#     when a ``tool.dispatch`` was seen for it, otherwise
#     ``ABORTED_BEFORE_DISPATCH``; a synthetic ``tool.result`` already in
#     the log (same statuses, no result_summary) projects its status as
#     the ToolMessage content.
# Checkpoint events (phase B): the preparer records a
# ``history.checkpoint`` payload when it compacts history for any-mode
# turn and the outcome settle emits it once; the most-covering
# checkpoint replaces every message up to its ``covered_through_id``
# (standing at the head) and later messages stay verbatim. Control events
# (loop.*, turn.*, scope.*, cache.hit, tool.step/tool.dispatch
# bookkeeping) are skipped.

_CHECKPOINT_EVENT_TYPES = frozenset({
    "history.checkpoint",
    "checkpoint.created",
    "compaction.checkpoint",
    "message.system",
})

#: Event types worth loading for projection. ``loop.model_request`` and
#: friends are deliberately excluded: they are large/right-size telemetry
#: the projector never reads.
PROJECTOR_EVENT_TYPES = (
    "message.user",
    "message.assistant",
    "message.system",
    "tool.call",
    "tool.result",
    "tool.dispatch",
    "history.checkpoint",
    "checkpoint.created",
    "compaction.checkpoint",
)

_SYNTHETIC_TOOL_STATUSES = frozenset({"ABORTED_BEFORE_DISPATCH", "TOOL_OUTCOME_UNKNOWN"})


def _event_fields(event: Any) -> tuple[str, dict[str, Any], Any]:
    """(event_type, payload, seq) for dict events and ORM/namespace rows."""
    if isinstance(event, dict):
        return (
            str(event.get("event_type") or ""),
            event.get("payload") or {},
            event.get("seq"),
        )
    return (
        str(getattr(event, "event_type", "") or ""),
        getattr(event, "payload", None) or {},
        getattr(event, "seq", None),
    )


def _event_run_id(event: Any) -> str:
    raw = event.get("run_id") if isinstance(event, dict) else getattr(event, "run_id", None)
    return str(raw) if raw else ""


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

    ``limit`` bounds the read (the caller derives it from the same
    per-session budget the legacy history uses); the newest events win,
    so a long session still projects its recent tail. Returned as plain
    dicts so they can travel through ``PreparedChatStream``/run values.

    Phase B: when ``branch_message_ids`` is given, only events belonging
    to that branch are returned — the ``message.*`` rows whose
    ``payload.message_id`` is in the branch, the tool/checkpoint events
    of the runs those messages settled under, checkpoint events whose
    ``covered_through_id`` is in the branch, and run-less (backfilled)
    tool/checkpoint events inside the branch messages' seq range.
    An explicitly empty branch returns ``[]`` (branch undeterminable:
    the caller falls back to the legacy projector rather than guessing
    across branches). ``None`` keeps the legacy session-wide read.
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
        # Checkpoint events anchored to a covered branch message, even
        # when their run is not among the branch messages' runs (e.g. a
        # compaction settled on a turn whose own messages are newer than
        # the selected history window).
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


def _projector_args(raw: Any) -> dict[str, Any]:
    """Tool args in the same sanitised shape stored tool_records carry."""
    args: Any = raw
    if isinstance(args, str):
        try:
            import json as _json

            args = _json.loads(args)
        except (TypeError, ValueError):
            args = {}
    if not isinstance(args, dict):
        args = {}
    try:
        from app.services.agent.tools.registry import _args_summary

        return _args_summary(args)
    except Exception:  # pragma: no cover - summary is a pure helper
        return args


def _projector_wire_name(registry: Any, name: str) -> str:
    try:
        from app.services.agent.tools.tool_calling import _wire_name

        return _wire_name(registry, name)
    except Exception:  # pragma: no cover - fallback mirrors _wire_name(None, ...)
        import re as _re

        return _re.sub(r"[^A-Za-z0-9_-]", "_", str(name or ""))


def _tool_result_text(payload: dict[str, Any], *, call_id: str, dispatched: bool) -> str:
    """ToolMessage content for one projected call (4000-char legacy cap)."""
    text = ""
    for key in ("result_summary", "result", "content"):
        value = payload.get(key)
        if isinstance(value, str) and value:
            text = value
            break
        if value is not None and not isinstance(value, str):
            text = str(value)
            break
    if not text:
        status = str(payload.get("status") or "")
        if status in _SYNTHETIC_TOOL_STATUSES or payload.get("synthetic"):
            text = status or "TOOL_OUTCOME_UNKNOWN"
        elif not payload:
            # No result event at all for this call: close it the way
            # settlement does (dispatched -> unknown, else aborted).
            text = "TOOL_OUTCOME_UNKNOWN" if dispatched else "ABORTED_BEFORE_DISPATCH"
    return text[:4000]


def project_messages_from_events(
    events: list[Any] | None,
    *,
    registry: Any = None,
    native_supported: bool = True,
    branch_message_ids: list[Any] | None = None,
) -> list[Any]:
    """Project session events to messages, anchored to the branch chain.

    Ordering (phase B): ``seq`` is *recording* order, not conversation
    order — an assistant can settle before its user event lands when
    turns race. Messages are therefore ordered by the branch chain:

    * when ``branch_message_ids`` is given (the cutover path, ids in
      conversation order from the preparer), only messages in that list
      are projected, in exactly that order; tool events attach via the
      run of their assistant message (falling back to the next
      assistant in seq order for run-less/backfilled events), and the
      single most-covering ``history.checkpoint`` (see below) replaces
      every message up to its ``covered_through_id`` and stands at the
      head (later messages stay verbatim; when that id is outside the
      selected window it also stands at the head, replacing nothing);
    * otherwise messages are walked along ``parent_message_id`` payload
      links (roots sorted by seq, children after their parent), with
      messages lacking a parent falling back to seq order among roots.

    Tool calls attach to their assistant by run_id when known, else to
    the next assistant message in seq order (the pre-phase-B rule);
    calls never followed by an assistant message are dropped rather
    than invented into a turn. Checkpoint events: in branch mode only
    the checkpoint covering the most branch messages is projected
    (later compactions fold earlier ones in, mirroring the preparer's
    single-slot checkpoint) and it replaces the covered span; unanchored
    mode does the same replacement when a checkpoint names a covered
    message in the projection, otherwise it keeps every checkpoint in
    seq-relative position. Everything else (``loop.*``/``turn.*``/
    ``scope.*``/``cache.hit``) is control/telemetry: skipped.
    """
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

    records: list[dict[str, Any]] = []
    for position, event in enumerate(events or []):
        event_type, payload, seq = _event_fields(event)
        if not isinstance(payload, dict):
            payload = {}
        sort_seq = seq if isinstance(seq, (int, float)) else float("inf")
        records.append({
            "event_type": event_type,
            "payload": payload,
            "seq": seq if isinstance(seq, (int, float)) else None,
            "sort_seq": sort_seq,
            "pos": position,
            "run_id": _event_run_id(event),
        })
    by_seq = sorted(records, key=lambda r: (r["sort_seq"], r["pos"]))

    branch: list[str] | None = None
    if branch_message_ids is not None:
        branch = []
        seen_branch: set[str] = set()
        for raw in branch_message_ids or []:
            text_id = str(raw or "")
            if text_id and text_id not in seen_branch:
                seen_branch.add(text_id)
                branch.append(text_id)
        if not branch:
            return []

    # --- message nodes (first event per message_id wins) -------------------
    nodes_by_id: dict[str, dict[str, Any]] = {}
    nodes: list[dict[str, Any]] = []
    for record in by_seq:
        if record["event_type"] not in ("message.user", "message.assistant"):
            continue
        payload = record["payload"]
        if payload.get("archived") or payload.get("purged"):
            continue
        message_id = str(payload.get("message_id") or "")
        if not message_id or message_id in nodes_by_id:
            continue
        parent_raw = (
            payload.get("parent_message_id")
            or payload.get("parent_id")
        )
        raw_content = payload.get("content")
        node = {
            "message_id": message_id,
            "role": "user" if record["event_type"] == "message.user" else "assistant",
            "content": raw_content,
            "has_content": isinstance(raw_content, str),
            "parent_id": str(parent_raw) if parent_raw else None,
            "run_id": record["run_id"],
            "sort_seq": record["sort_seq"],
            "pos": record["pos"],
        }
        nodes_by_id[message_id] = node
        nodes.append(node)

    run_to_assistant: dict[str, str] = {}
    for node in nodes:
        if node["role"] == "assistant" and node["run_id"]:
            run_to_assistant.setdefault(node["run_id"], node["message_id"])

    if branch is not None:
        ordered: list[dict[str, Any]] = [
            nodes_by_id[mid] for mid in branch if mid in nodes_by_id
        ]
        if len(ordered) != len(branch):
            return []
    else:
        children: dict[str, list[dict[str, Any]]] = {}
        roots: list[dict[str, Any]] = []
        for node in nodes:
            parent_id = node["parent_id"]
            if parent_id and parent_id in nodes_by_id and parent_id != node["message_id"]:
                children.setdefault(parent_id, []).append(node)
            else:
                roots.append(node)
        for siblings in children.values():
            siblings.sort(key=lambda n: (n["sort_seq"], n["pos"]))
        roots.sort(key=lambda n: (n["sort_seq"], n["pos"]))
        ordered = []
        visited: set[str] = set()

        def _walk(node: dict[str, Any]) -> None:
            if node["message_id"] in visited:
                return
            visited.add(node["message_id"])
            ordered.append(node)
            for child in children.get(node["message_id"], []):
                _walk(child)

        for root in roots:
            _walk(root)
        for node in sorted(nodes, key=lambda n: (n["sort_seq"], n["pos"])):
            if node["message_id"] not in visited:
                _walk(node)

    ordered_ids = {node["message_id"] for node in ordered}
    branch_index = {mid: idx for idx, mid in enumerate(branch or [])}

    # --- tool calls: assign each call to its assistant ----------------------
    assistant_in_seq: list[str] = [
        str(r["payload"].get("message_id") or "")
        for r in by_seq
        if r["event_type"] == "message.assistant" and r["payload"].get("message_id")
    ]
    # Seq position of each record for the "next assistant" fallback.
    seq_rank = {id(r): idx for idx, r in enumerate(by_seq)}
    next_assistant_by_rank: list[str | None] = [None] * (len(by_seq) + 1)
    upcoming: str | None = None
    for idx in range(len(by_seq) - 1, -1, -1):
        next_assistant_by_rank[idx] = upcoming
        if by_seq[idx]["event_type"] == "message.assistant":
            mid = str(by_seq[idx]["payload"].get("message_id") or "")
            if mid:
                upcoming = mid

    dispatched_ids: set[str] = set()
    results_by_id: dict[str, dict[str, Any]] = {}
    for record in by_seq:
        call_id = str(record["payload"].get("call_id") or "").strip()
        if not call_id:
            continue
        if record["event_type"] == "tool.dispatch":
            dispatched_ids.add(call_id)
        elif record["event_type"] == "tool.result":
            results_by_id[call_id] = record["payload"]

    calls_by_assistant: dict[str, list[dict[str, Any]]] = {}
    seen_calls: dict[str, dict[str, Any]] = {}
    for record in by_seq:
        if record["event_type"] != "tool.call":
            continue
        payload = record["payload"]
        call_id = str(payload.get("call_id") or "").strip()
        name = str(payload.get("name") or "").strip()
        if not call_id or not name:
            continue
        if call_id in seen_calls:
            seen_calls[call_id].update(payload)
            continue
        assistant_id = ""
        if record["run_id"] and record["run_id"] in run_to_assistant:
            assistant_id = run_to_assistant[record["run_id"]]
        else:
            nxt = next_assistant_by_rank[seq_rank[id(record)]]
            assistant_id = nxt or ""
        entry = dict(payload)
        entry["_sort_seq"] = record["sort_seq"]
        entry["_pos"] = record["pos"]
        seen_calls[call_id] = entry
        if assistant_id:
            calls_by_assistant.setdefault(assistant_id, []).append(entry)
    for call_list in calls_by_assistant.values():
        call_list.sort(key=lambda c: (c.get("_sort_seq", 0), c.get("_pos", 0)))

    # --- checkpoint events ---------------------------------------------------
    def _checkpoint_text(payload: dict[str, Any]) -> str:
        for key in ("content", "summary", "text"):
            value = payload.get(key)
            if isinstance(value, str) and value:
                return value
        return ""

    checkpoint_blocks: list[tuple[int, str]] = []  # (insert index, text)
    checkpoint_records = [
        r for r in by_seq if r["event_type"] in _CHECKPOINT_EVENT_TYPES
    ]
    # Index in ``ordered`` up to (and including) which the winning
    # checkpoint replaces messages: nodes at or before it are dropped
    # from the projection and the checkpoint stands at the head instead.
    # -1 = no covering checkpoint (legacy insert-in-place behaviour).
    # Legacy checkpoint payloads without ``reason`` are treated as
    # trigger compactions here — coverage, not reason, drives replacement.
    covered_cutoff = -1
    ordered_index = {node["message_id"]: i for i, node in enumerate(ordered)}
    if checkpoint_records:
        if branch is not None:
            included: list[dict[str, Any]] = []
            for record in checkpoint_records:
                payload = record["payload"]
                covered = str(payload.get("covered_through_id") or "")
                run_assistant = run_to_assistant.get(record["run_id"], "")
                if (
                    (covered and covered in branch_index)
                    or (run_assistant and run_assistant in ordered_ids)
                    or (covered and covered in ordered_ids)
                ):
                    included.append(record)
            if included:
                def _coverage(record: dict[str, Any]) -> tuple[int, float, int]:
                    covered = str(record["payload"].get("covered_through_id") or "")
                    idx = branch_index.get(covered, -1)
                    if idx < 0 and covered in ordered_ids:
                        idx = ordered_index.get(covered, -1)
                    return (idx, record["sort_seq"], record["pos"])

                best = max(included, key=_coverage)
                text = _checkpoint_text(best["payload"])
                if text:
                    covered = str(best["payload"].get("covered_through_id") or "")
                    if covered in ordered_ids:
                        # The checkpoint replaces every message up to and
                        # including covered_through_id; later messages
                        # stay verbatim after it.
                        covered_cutoff = ordered_index[covered]
                        checkpoint_blocks.append((0, text))
                    elif covered and covered in branch_index:
                        # Covered span fell outside the selected window:
                        # the checkpoint stands at the head (legacy slot).
                        checkpoint_blocks.append((0, text))
                    else:
                        checkpoint_blocks.append((0, text))
        else:
            covering = [
                record
                for record in checkpoint_records
                if str(record["payload"].get("covered_through_id") or "") in ordered_index
                and _checkpoint_text(record["payload"])
            ]
            if covering:
                def _covering_key(record: dict[str, Any]) -> tuple[int, float, int]:
                    covered = str(record["payload"].get("covered_through_id") or "")
                    return (ordered_index.get(covered, -1), record["sort_seq"], record["pos"])

                best = max(covering, key=_covering_key)
                covered_cutoff = ordered_index[
                    str(best["payload"].get("covered_through_id") or "")
                ]
                checkpoint_blocks.append((0, _checkpoint_text(best["payload"])))
            else:
                for record in checkpoint_records:
                    text = _checkpoint_text(record["payload"])
                    if not text:
                        continue
                    insert_at = len(ordered)
                    for idx, node in enumerate(ordered):
                        if node["sort_seq"] > record["sort_seq"]:
                            insert_at = idx
                            break
                    checkpoint_blocks.append((insert_at, text))

    if covered_cutoff >= 0:
        ordered = ordered[covered_cutoff + 1:]
        ordered_ids = {node["message_id"] for node in ordered}

    if any(not node.get("has_content") for node in ordered):
        return []

    checkpoints_at: dict[int, list[str]] = {}
    for insert_at, text in checkpoint_blocks:
        checkpoints_at.setdefault(max(0, min(insert_at, len(ordered))), []).append(text)

    # --- assemble -------------------------------------------------------------
    projected: list[Any] = []

    def _emit_checkpoints(index: int) -> None:
        for text in checkpoints_at.get(index, []):
            projected.append(SystemMessage(content=text))

    for idx, node in enumerate(ordered):
        _emit_checkpoints(idx)
        content = node["content"]
        content = content if isinstance(content, str) else str(content or "")
        if node["role"] == "user":
            projected.append(HumanMessage(content=content))
            continue
        calls = calls_by_assistant.get(node["message_id"], []) if native_supported else []
        if not calls:
            projected.append(AIMessage(content=content))
            continue
        tool_calls: list[dict[str, Any]] = []
        tool_messages: list[Any] = []
        for entry in calls:
            call_id = str(entry.get("call_id") or "")
            name = str(entry.get("name") or "")
            args = _projector_args(entry.get("args"))
            wire = _projector_wire_name(registry, name)
            tool_calls.append({"name": wire, "args": args, "id": call_id, "type": "tool_call"})
            result_payload = results_by_id.get(call_id) or {}
            tool_messages.append(
                ToolMessage(
                    content=_tool_result_text(
                        result_payload,
                        call_id=call_id,
                        dispatched=call_id in dispatched_ids,
                    ),
                    tool_call_id=call_id,
                    name=wire,
                    additional_kwargs={
                        "tool_call_args": args,
                        "native_tool_call": True,
                    },
                )
            )
        projected.append(AIMessage(content=content, tool_calls=tool_calls))
        projected.extend(tool_messages)
    _emit_checkpoints(len(ordered))
    return projected


def _normalize_message(message: Any) -> tuple[str, str, tuple, str]:
    """(role, whitespace-normalised content, tool_calls, tool_call_id)."""
    if isinstance(message, dict):
        role = str(message.get("role") or "").strip().lower()
        raw_content = message.get("content") or ""
        tool_calls_raw = message.get("tool_calls") or []
        tool_call_id = str(message.get("tool_call_id") or "")
    else:
        raw_type = str(getattr(message, "type", "") or "").strip().lower()
        role = {
            "human": "user",
            "ai": "assistant",
            "tool": "tool",
            "system": "system",
        }.get(raw_type, raw_type)
        if not role:
            class_name = type(message).__name__.lower()
            role = {"humanmessage": "user", "aimessage": "assistant", "toolmessage": "tool", "systemmessage": "system"}.get(class_name, "")
        raw_content = getattr(message, "content", "") or ""
        tool_calls_raw = getattr(message, "tool_calls", None) or []
        tool_call_id = str(getattr(message, "tool_call_id", "") or "")
    content = raw_content if isinstance(raw_content, str) else str(raw_content or "")
    normalized_content = " ".join(content.split())
    tool_calls: list[tuple[str, str]] = []
    for call in tool_calls_raw:
        if not isinstance(call, dict):
            continue
        args = call.get("args")
        try:
            import json as _json

            args_repr = _json.dumps(args if args is not None else {}, sort_keys=True, default=str, ensure_ascii=False)
        except (TypeError, ValueError):
            args_repr = repr(args)
        tool_calls.append((str(call.get("name") or ""), args_repr))
    return role, normalized_content, tuple(tool_calls), tool_call_id


def compare_projected_messages(
    old_messages: list[Any] | None,
    new_messages: list[Any] | None,
    *,
    max_messages: int | None = None,
) -> dict[str, Any]:
    """Order-sensitive comparison of the legacy vs event-log projections.

    Both lists are first truncated to their newest ``max_messages``
    entries (when given) so the comparison stays inside the same budget
    the legacy history assembly uses. ``differences`` entries carry only
    ``index``/``kind``/a short detail (lengths and role/tool names) —
    never message content.
    """
    old_list = list(old_messages or [])
    new_list = list(new_messages or [])
    if max_messages and int(max_messages) > 0:
        old_list = old_list[-int(max_messages):]
        new_list = new_list[-int(max_messages):]
    old_norm = [_normalize_message(m) for m in old_list]
    new_norm = [_normalize_message(m) for m in new_list]

    differences: list[dict[str, Any]] = []
    for index in range(max(len(old_norm), len(new_norm))):
        if index >= len(old_norm):
            differences.append({
                "index": index,
                "kind": "extra_message",
                "detail": f"only in event projection role={new_norm[index][0]}",
            })
            continue
        if index >= len(new_norm):
            differences.append({
                "index": index,
                "kind": "missing_message",
                "detail": f"only in legacy projection role={old_norm[index][0]}",
            })
            continue
        old_role, old_content, old_tools, old_tool_id = old_norm[index]
        new_role, new_content, new_tools, new_tool_id = new_norm[index]
        if old_role != new_role:
            differences.append({
                "index": index,
                "kind": "role_mismatch",
                "detail": f"legacy={old_role} event={new_role}",
            })
            continue
        if old_tools != new_tools or old_tool_id != new_tool_id:
            old_names = [name for name, _args in old_tools]
            new_names = [name for name, _args in new_tools]
            differences.append({
                "index": index,
                "kind": "tool_mismatch",
                "detail": (
                    f"tool_calls legacy={old_names} event={new_names} "
                    f"tool_call_id legacy={old_tool_id or '-'} event={new_tool_id or '-'}"
                )[:200],
            })
        if old_content != new_content:
            differences.append({
                "index": index,
                "kind": "content_mismatch",
                "detail": (
                    f"content differs legacy_chars={len(old_content)} "
                    f"event_chars={len(new_content)}"
                ),
            })
    return {
        "matched": not differences,
        "differences": differences,
        "old_length": len(old_list),
        "new_length": len(new_list),
        "old_count": len(old_list),
        "new_count": len(new_list),
    }


def shadow_compare_projected(
    old_messages: list[Any] | None,
    events: list[Any] | None,
    *,
    registry: Any = None,
    native_supported: bool = True,
    max_messages: int | None = None,
    record_metrics: bool = True,
    branch_message_ids: list[Any] | None = None,
) -> dict[str, Any]:
    """Build the event projection, compare it, record metrics, return both.

    The returned dict is the :func:`compare_projected_messages` result
    plus ``build_seconds`` and ``projected_messages`` (so a cutover
    caller can reuse the build instead of projecting twice). Metrics
    failures never break the caller.
    """
    import time as _time

    started = _time.perf_counter()
    projected = project_messages_from_events(
        events, registry=registry, native_supported=native_supported,
        branch_message_ids=branch_message_ids,
    )
    build_seconds = _time.perf_counter() - started
    result = compare_projected_messages(
        old_messages, projected, max_messages=max_messages
    )
    if record_metrics:
        try:
            from app.observability.metrics import record_session_event_projector_shadow

            record_session_event_projector_shadow(
                "match" if result["matched"] else "mismatch", build_seconds
            )
        except Exception:
            pass
    result["build_seconds"] = build_seconds
    result["projected_messages"] = projected
    return result
