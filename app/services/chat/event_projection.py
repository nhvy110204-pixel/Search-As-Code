"""Pure projection of session events to LangChain messages."""
from __future__ import annotations

import json
import re
from typing import Any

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


def _projector_args(raw: Any) -> dict[str, Any]:
    """Tool args in the same sanitised shape stored tool_records carry."""
    args: Any = raw
    if isinstance(args, str):
        try:
            args = json.loads(args)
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
        return re.sub(r"[^A-Za-z0-9_-]", "_", str(name or ""))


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
      single most-covering ``history.checkpoint`` replaces
      every message up to its ``covered_through_id`` and stands at the
      head (later messages stay verbatim; when that id is outside the
      selected window it also stands at the head, replacing nothing);
    * otherwise messages are walked along ``parent_message_id`` payload
      links (roots sorted by seq, children after their parent), with
      messages lacking a parent falling back to seq order among roots.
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

    checkpoint_blocks: list[tuple[int, str]] = []
    checkpoint_records = [
        r for r in by_seq if r["event_type"] in _CHECKPOINT_EVENT_TYPES
    ]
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
                        covered_cutoff = ordered_index[covered]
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
