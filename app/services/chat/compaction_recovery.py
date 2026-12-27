"""Context-overflow recovery for chat turns (production compaction, Việc 1).

When a provider rejects a turn because the input exceeds the model's real
context window — which can happen even below our own compaction trigger,
because our token estimate can be lower than the provider's — the turn
force-compacts its history once and retries the main model call exactly
once. The classifier is the pure ``is_context_overflow_error`` in
``app.core.llm.retry``; this module owns the one-shot retry wrapper and
the in-memory (dict-entry) forced compaction used when the failure
surfaces inside the agent loop, where only ``conversation_history``
entries (no DB rows) are at hand.

The normal prepare-time path (trigger / manual ``/compact``) still goes
through ``ChatStreamPreparer`` and its DB-persisted ``_llm_compacted_block``
fold-in; the entry-level compaction here mirrors its excerpt rules
(``ContextCompactor.compact_message``) so a recovered turn looks exactly
like a prepare-time compacted one to every downstream consumer.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Awaitable, Callable
from types import SimpleNamespace
from typing import Any, TypeVar

from app.config.settings import settings
from app.core.llm.retry import is_context_overflow_error
from app.services.chat.preparer import ContextCompactor
from app.shared.enums import MessageRole

logger = logging.getLogger(__name__)

T = TypeVar("T")


async def run_with_overflow_recovery(
    operation: Callable[[Any], Awaitable[T]],
    *,
    rebuild: Callable[[], Awaitable[Any] | Any],
    enabled: bool = True,
) -> T:
    """Run ``operation(None)``; on a context overflow, rebuild once, retry once.

    ``rebuild`` is an async (or sync) callable producing the replacement
    input for the retry (e.g. a forced-compaction result), or ``None``
    when compaction cannot shrink the history — in that case the original
    error propagates unchanged. Only genuine overflow errors trigger the
    rebuild (see ``is_context_overflow_error``); every other error, and a
    second overflow after the retry, surfaces without further attempts —
    this wrapper never loops and never swallows a failure. Normal turns
    pay nothing: the rebuild callable is only invoked after a real
    provider overflow.
    """
    try:
        return await operation(None)
    except Exception as exc:
        if not enabled or not is_context_overflow_error(exc):
            raise
        original = exc
    from app.observability.metrics import OVERFLOW_RECOVERY_TOTAL

    OVERFLOW_RECOVERY_TOTAL.labels(result="detected").inc()
    rebuilt = rebuild()
    if isinstance(rebuilt, Awaitable):
        rebuilt = await rebuilt
    if rebuilt is None:
        OVERFLOW_RECOVERY_TOTAL.labels(result="failed").inc()
        raise original
    try:
        result = await operation(rebuilt)
    except Exception as second:
        OVERFLOW_RECOVERY_TOTAL.labels(result="failed").inc()
        if is_context_overflow_error(second):
            # Still overflowing after compaction: surface the original
            # error exactly as the pre-recovery behaviour did.
            raise original from second
        raise
    OVERFLOW_RECOVERY_TOTAL.labels(result="recovered").inc()
    return result


def _entry_role(entry: dict[str, Any]) -> str:
    return str(entry.get("role") or "").strip().lower()


def _entry_message(entry: dict[str, Any]) -> SimpleNamespace:
    """ChatMessage-shaped view of a history entry for the excerpt helper."""
    raw_id = str(entry.get("message_id") or "")
    try:
        message_id = uuid.UUID(raw_id)
    except (TypeError, ValueError):
        message_id = uuid.uuid4()
    role_value = _entry_role(entry)
    role = (
        MessageRole.ASSISTANT.value
        if role_value == "assistant"
        else MessageRole.USER.value
    )
    return SimpleNamespace(
        id=message_id,
        role=MessageRole(role),
        content=str(entry.get("content") or ""),
        metadata_={},
    )


def _entries_transcript(entries: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for entry in entries:
        role = _entry_role(entry).upper() or "MESSAGE"
        content = str(entry.get("content") or "")[:2000]
        mapping = ""
        records = entry.get("citations")
        if isinstance(records, list) and records:
            parts = [
                f"[{rec.get('evidence_index')}] document_id={rec.get('document_id')} "
                f"page_number={rec.get('page_number')}"
                for rec in records
                if isinstance(rec, dict)
            ]
            if parts:
                mapping = " (citation mapping: " + "; ".join(parts) + ")"
        lines.append(f"{role}: {content}{mapping}")
    return "\n\n".join(lines)


def split_forced_history(
    entries: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(recent verbatim tail, older span) keeping the newest pair verbatim.

    Mirrors ``ChatStreamPreparer._select_forced_compaction_window`` for
    dict entries: the newest user+assistant pair always stays verbatim;
    a history not ending in a pair keeps only its newest message.
    """
    usable = [
        entry
        for entry in entries
        if isinstance(entry, dict) and _entry_role(entry) in {"user", "assistant"}
    ]
    if not usable:
        return [], []
    if (
        len(usable) >= 2
        and _entry_role(usable[-1]) == "assistant"
        and _entry_role(usable[-2]) == "user"
    ):
        return list(usable[-2:]), list(usable[:-2])
    return list(usable[-1:]), list(usable[:-1])


async def compact_history_entries_async(
    entries: list[dict[str, Any]] | None,
    *,
    llm_summarize: Any = None,
    reason: str = "overflow_recovery",
) -> tuple[list[dict[str, Any]], dict[str, Any]] | None:
    """Force-compact ``conversation_history`` dict entries.

    Returns ``(new_entries, checkpoint_payload)`` or ``None`` when there
    is nothing older than the newest pair to compact, or when the
    resulting block is not smaller than the verbatim older span (a retry
    would not help, so the caller surfaces the original overflow). The
    LLM path (``llm_summarize(system, human)``) is tried first — the same
    structured-checkpoint prompt as prepare-time compaction — and any
    failure falls back to the deterministic extractive block.
    """
    selected, older = split_forced_history(list(entries or []))
    if not older:
        logger.info("nothing_to_compact reason=%s entries=%s", reason, len(entries or []))
        return None

    block: str | None = None
    if llm_summarize is not None:
        try:
            from app.services.agent.prompts import load_prompt

            human = _entries_transcript(older)
            if human.strip():
                summary = str(
                    await llm_summarize(load_prompt("history_compaction_system.txt"), human)
                    or ""
                ).strip()
                if summary:
                    max_chars = ContextCompactor.max_compacted_chars()
                    block = ContextCompactor.HEADER_LLM + "\n" + summary[:max_chars]
        except Exception:
            logger.warning(
                "LLM history compaction failed; using extractive fallback",
                exc_info=True,
            )
            block = None
    from app.observability.metrics import HISTORY_COMPACTION_TOTAL

    if not block:
        block = ContextCompactor.compact_block([_entry_message(e) for e in older])
        HISTORY_COMPACTION_TOTAL.labels(
            method="extractive", result="fallback"
        ).inc()
    else:
        HISTORY_COMPACTION_TOTAL.labels(method="llm", result="success").inc()

    older_chars = sum(len(str(e.get("content") or "")) for e in older)
    if not block or len(block) >= older_chars:
        logger.info(
            "nothing_to_compact reason=%s block_chars=%s older_chars=%s",
            reason, len(block or ""), older_chars,
        )
        return None

    new_entries: list[dict[str, Any]] = []
    for entry in older:
        excerpt = dict(entry)
        excerpt["content"] = ContextCompactor.compact_message(_entry_message(entry))
        new_entries.append(excerpt)
    for entry in selected:
        new_entries.append(dict(entry))

    covered_through = older[-1].get("message_id")
    checkpoint = {
        "content": block,
        "summary": block,
        "covered_through_id": str(covered_through) if covered_through else None,
        "covered_count": len(older),
        "version": str(
            getattr(settings, "HISTORY_COMPACTION_PROMPT_VERSION", "v1") or "v1"
        ),
        "reason": reason or "overflow_recovery",
    }
    logger.info(
        "history force-compacted reason=%s covered_count=%s older_chars=%s block_chars=%s",
        checkpoint["reason"], len(older), older_chars, len(block),
    )
    return new_entries, checkpoint
