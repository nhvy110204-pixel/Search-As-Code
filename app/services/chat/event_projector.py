"""Shadow projection of completed conversation messages from session events."""
from __future__ import annotations

from typing import Any

from sqlalchemy import select

from app.models.session_event import SessionEvent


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
# Checkpoint/summary events: no producer emits one today (compaction
# lives in the preparer, not the log), so in practice there is nothing to
# project — the recognised types below are honoured if/when a producer
# appears, in their relative position, and are otherwise absent (nothing
# is invented). Control events (loop.*, turn.*, scope.*, cache.hit,
# tool.step/tool.dispatch bookkeeping) are skipped.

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


def load_recent_session_events(db: Any, session_id: Any, *, limit: int = 600) -> list[dict[str, Any]]:
    """Most recent projector-relevant events of a session, ascending by seq.

    ``limit`` bounds the read (the caller derives it from the same
    per-session budget the legacy history uses); the newest events win,
    so a long session still projects its recent tail. Returned as plain
    dicts so they can travel through ``PreparedChatStream``/run values.
    """
    rows = list(db.execute(
        select(SessionEvent)
        .where(
            SessionEvent.session_id == session_id,
            SessionEvent.event_type.in_(PROJECTOR_EVENT_TYPES),
        )
        .order_by(SessionEvent.seq.desc())
        .limit(max(1, int(limit)))
    ).scalars().all())
    rows.reverse()
    return [
        {
            "event_type": row.event_type,
            "payload": row.payload or {},
            "run_id": str(row.run_id) if getattr(row, "run_id", None) else None,
            "seq": row.seq,
        }
        for row in rows
    ]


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
) -> list[Any]:
    """Project session events (any order; sorted by ``seq``) to messages.

    Returns LangChain ``HumanMessage``/``AIMessage``/``ToolMessage``
    (plus ``SystemMessage`` for checkpoint/system events when present).
    Tool calls are buffered per turn and attached to the next
    ``message.assistant``; calls never followed by an assistant message
    are dropped rather than invented into a turn (settlement normally
    writes both the synthetic result and the assistant anchor).
    """
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

    indexed: list[tuple[int, Any]] = []
    for position, event in enumerate(events or []):
        _etype, _payload, seq = _event_fields(event)
        sort_seq = seq if isinstance(seq, (int, float)) else None
        indexed.append((sort_seq if sort_seq is not None else float("inf"), position, event))
    indexed.sort(key=lambda item: (item[0], item[1]))

    projected: list[Any] = []
    pending: list[dict[str, Any]] = []          # tool.call payloads, in order
    pending_by_id: dict[str, dict[str, Any]] = {}
    results_by_id: dict[str, dict[str, Any]] = {}
    dispatched_ids: set[str] = set()

    def _drop_pending() -> None:
        pending.clear()
        pending_by_id.clear()
        results_by_id.clear()
        dispatched_ids.clear()

    for _sort_seq, _pos, event in indexed:
        event_type, payload, _seq = _event_fields(event)
        if not isinstance(payload, dict):
            payload = {}
        if event_type == "message.user":
            _drop_pending()
            content = payload.get("content")
            projected.append(HumanMessage(content=content if isinstance(content, str) else str(content or "")))
        elif event_type == "tool.call":
            call_id = str(payload.get("call_id") or "").strip()
            name = str(payload.get("name") or "").strip()
            if not call_id or not name:
                continue
            if call_id in pending_by_id:
                pending_by_id[call_id].update(payload)
                continue
            record = dict(payload)
            pending.append(record)
            pending_by_id[call_id] = record
        elif event_type == "tool.dispatch":
            call_id = str(payload.get("call_id") or "").strip()
            if call_id:
                dispatched_ids.add(call_id)
        elif event_type == "tool.result":
            call_id = str(payload.get("call_id") or "").strip()
            if call_id:
                results_by_id[call_id] = payload
        elif event_type in _CHECKPOINT_EVENT_TYPES:
            _drop_pending()
            text = ""
            for key in ("content", "summary", "text"):
                value = payload.get(key)
                if isinstance(value, str) and value:
                    text = value
                    break
            if text:
                projected.append(SystemMessage(content=text))
        elif event_type == "message.assistant":
            content = payload.get("content")
            content = content if isinstance(content, str) else str(content or "")
            if not native_supported or not pending:
                projected.append(AIMessage(content=content))
                _drop_pending()
                continue
            tool_calls: list[dict[str, Any]] = []
            tool_messages: list[Any] = []
            for record in pending:
                call_id = str(record.get("call_id") or "")
                name = str(record.get("name") or "")
                args = _projector_args(record.get("args"))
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
            _drop_pending()
        # Everything else (turn.*, loop.*, scope.*, cache.hit, ...) is
        # control/telemetry for the projector: skipped on purpose.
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
        events, registry=registry, native_supported=native_supported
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
