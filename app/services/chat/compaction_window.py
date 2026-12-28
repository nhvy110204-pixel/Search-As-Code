"""Compaction window selection, extractive summary, and message metadata helpers."""
from __future__ import annotations

import re
from typing import Any

from app.config.settings import settings
from app.models.chat_message import ChatMessage
from app.schemas.dto.source import EvidenceRecord
from app.services.chat.constants import SYSTEM_PROMPT
from app.services.chat.context_budget import max_compacted_chars
from app.shared.enums import MessageRole

_CITATION_MARKER_RE = re.compile(r"\[(\d+)\]")


class ContextCompactor:
    """Cross-run history compaction.

    The synchronous path is deterministic (extractive): older messages are
    compressed to their first lines with any citation markers preserved,
    and the full validated ``citation_evidence`` metadata stays attached
    in ``history_context`` so the finalizer can still revalidate
    follow-ups that rewrite a previous answer. Recent messages stay
    verbatim. The async path additionally tries an LLM structured
    checkpoint and falls back to this extractive block on any failure.
    """

    HEADER_EXTRACTIVE = (
        "[Compacted earlier conversation — extractive summary, oldest first; "
        "citation markers/metadata are preserved for revalidation.]"
    )
    HEADER_LLM = "[LLM-compacted earlier conversation — structured checkpoint]"

    MAX_COMPACTED_CHARS = 8000
    EXCERPT_LINE_CHARS = 240
    EXCERPT_MAX_LINES = 2

    @classmethod
    def compact_message(cls, message: ChatMessage) -> str:
        content = message.content or ""
        lines = [line.strip() for line in content.splitlines() if line.strip()]
        excerpt_lines = [
            line[: cls.EXCERPT_LINE_CHARS]
            for line in lines[: cls.EXCERPT_MAX_LINES]
        ]
        excerpt = " ".join(excerpt_lines)
        markers = sorted(
            {int(m) for m in _CITATION_MARKER_RE.findall(content)}
        )
        if markers:
            marker_text = ", ".join(f"[{m}]" for m in markers)
            excerpt = f"{excerpt} [citations preserved: {marker_text}]"
        role = message.role.value.upper() if message.role else "MESSAGE"
        return f"- {role}: {excerpt}"

    @classmethod
    def max_compacted_chars(cls) -> int:
        return max_compacted_chars(cls.MAX_COMPACTED_CHARS)

    @classmethod
    def compact_block(cls, older: list[ChatMessage]) -> str:
        lines = [cls.compact_message(message) for message in older]
        header = cls.HEADER_EXTRACTIVE + "\n"
        max_chars = cls.max_compacted_chars()
        while lines and len(header) + len("\n".join(lines)) > max_chars:
            lines.pop(0)
        block = header + "\n".join(lines)
        if len(block) > max_chars:
            keep = max_chars - len(header)
            block = header + (block[len(header):][-keep:] if keep > 0 else "")
        return block


def select_forced_compaction_window(
    usable_history: list[ChatMessage],
) -> tuple[list[ChatMessage], list[ChatMessage]]:
    """Forced split (manual ``/compact`` / overflow recovery).

    Always keeps the newest completed user+assistant pair verbatim (or
    the single newest message) and compacts everything older.
    """
    if not usable_history:
        return [], []
    if (
        len(usable_history) >= 2
        and usable_history[-1].role == MessageRole.ASSISTANT
        and usable_history[-2].role == MessageRole.USER
    ):
        return list(usable_history[-2:]), list(usable_history[:-2])
    return list(usable_history[-1:]), list(usable_history[:-1])


def select_compaction_window(
    usable_history: list[ChatMessage],
    current_message: str,
) -> tuple[list[ChatMessage], list[ChatMessage]]:
    """Split history into (recent verbatim window, older span).

    Guarantees the single newest user+assistant pair is ALWAYS retained
    verbatim, even if it alone exceeds the budget.
    """
    reserve = min(
        ContextCompactor.MAX_COMPACTED_CHARS,
        max(1000, settings.CHAT_HISTORY_MAX_CHARS // 5),
    )
    budget = settings.CHAT_HISTORY_MAX_CHARS - reserve
    budget_used = len(SYSTEM_PROMPT) + len(current_message)
    selected: list[ChatMessage] = []
    for index, message in enumerate(reversed(usable_history)):
        next_size = len(message.content or "")
        if budget_used + next_size > budget:
            completes_newest_pair = (
                index == 1
                and len(selected) == 1
                and selected[0].role == MessageRole.ASSISTANT
                and message.role == MessageRole.USER
            )
            if index != 0 and not completes_newest_pair:
                break
        budget_used += next_size
        selected.append(message)
    selected.reverse()
    selected_ids = {message.id for message in selected}
    older = [m for m in usable_history if m.id not in selected_ids]
    return selected, older


def tool_records_metadata(message: ChatMessage) -> list[dict[str, Any]]:
    """FREE_LOOP tool history stored on the assistant message."""
    if message.role != MessageRole.ASSISTANT:
        return []
    metadata = message.metadata_ if isinstance(message.metadata_, dict) else {}
    raw_records = metadata.get("tool_records", [])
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


def tool_order_metadata(message: ChatMessage) -> list[str]:
    """Frozen wire-name order stored on the assistant message."""
    if message.role != MessageRole.ASSISTANT:
        return []
    metadata = message.metadata_ if isinstance(message.metadata_, dict) else {}
    raw = metadata.get("tool_order")
    if not isinstance(raw, list):
        return []
    order: list[str] = []
    seen: set[str] = set()
    for item in raw:
        if isinstance(item, str) and item.strip() and item.strip() not in seen:
            seen.add(item.strip())
            order.append(item.strip())
    return order


def validated_citation_metadata(message: ChatMessage) -> list[dict[str, Any]]:
    """Validated EvidenceRecord entries attached to an assistant message."""
    if message.role != MessageRole.ASSISTANT:
        return []
    metadata = message.metadata_ if isinstance(message.metadata_, dict) else {}
    raw_records = metadata.get("citation_evidence", [])
    if not isinstance(raw_records, list):
        return []
    records: list[dict[str, Any]] = []
    for raw_record in raw_records:
        try:
            record = EvidenceRecord.model_validate(raw_record)
        except (TypeError, ValueError):
            continue
        records.append(record.model_dump(mode="json"))
    return records


def with_tool_metadata(entry: dict[str, Any], message: ChatMessage) -> dict[str, Any]:
    """Attach FREE_LOOP ``tool_records``/``tool_order`` when stored."""
    tool_records = tool_records_metadata(message)
    if tool_records:
        entry["tool_records"] = tool_records
    tool_order = tool_order_metadata(message)
    if tool_order:
        entry["tool_order"] = tool_order
    return entry
