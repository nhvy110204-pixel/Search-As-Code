"""Shadow comparison between legacy and event-log message projections."""
from __future__ import annotations

import json
import time
from typing import Any

from sqlalchemy import select

from app.models.session_event import SessionEvent
from app.services.chat.event_projection import (
    project_event_messages,
    project_messages_from_events,
)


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
            role = {
                "humanmessage": "user",
                "aimessage": "assistant",
                "toolmessage": "tool",
                "systemmessage": "system",
            }.get(class_name, "")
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
            args_repr = json.dumps(
                args if args is not None else {},
                sort_keys=True,
                default=str,
                ensure_ascii=False,
            )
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
    """Order-sensitive comparison of the legacy vs event-log projections."""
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
    """Build the event projection, compare it, record metrics, return both."""
    started = time.perf_counter()
    projected = project_messages_from_events(
        events,
        registry=registry,
        native_supported=native_supported,
        branch_message_ids=branch_message_ids,
    )
    build_seconds = time.perf_counter() - started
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
