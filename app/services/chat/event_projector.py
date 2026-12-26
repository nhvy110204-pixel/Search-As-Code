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
