"""Token and character budget resolution for chat history compaction."""

from __future__ import annotations

import logging
import uuid
from typing import Any

from app.config.settings import settings
from app.core.llm.context_window import resolve_effective_context_window
from app.models.chat_session import ChatSession
from app.models.user_llm_key import UserLLMKey

logger = logging.getLogger(__name__)

DEFAULT_MAX_COMPACTED_CHARS = 8000


def max_compacted_chars(default: int = DEFAULT_MAX_COMPACTED_CHARS) -> int:
    """Return the configured maximum character length for a compacted block."""
    try:
        value = int(getattr(settings, "HISTORY_COMPACTION_MAX_CHARS", 0) or 0)
    except (TypeError, ValueError):
        value = 0
    return value or default


def compaction_reserve_chars(max_chars: int = DEFAULT_MAX_COMPACTED_CHARS) -> int:
    """Return the character budget reserved for the compacted summary block."""
    return min(
        max_chars,
        max(1000, settings.CHAT_HISTORY_MAX_CHARS // 5),
    )


def compaction_window_budget_chars(max_chars: int = DEFAULT_MAX_COMPACTED_CHARS) -> int:
    """Return the remaining character budget for the verbatim recent window."""
    return settings.CHAT_HISTORY_MAX_CHARS - compaction_reserve_chars(max_chars)


def resolve_session_model_name(db: Any, session_id: uuid.UUID) -> str:
    """Model whose window should size compaction for this session.

    The session's BYOK key default_model when bound, else the configured
    platform default. Any lookup failure falls back to the default.
    """
    try:
        if db is not None:
            session = db.get(ChatSession, session_id)
            key_id = getattr(session, "llm_key_id", None) if session else None
            if key_id:
                key = db.get(UserLLMKey, key_id)
                model = getattr(key, "default_model", None)
                if model:
                    return str(model)
    except Exception:
        logger.debug(
            "Compaction model resolution failed; using configured default",
            exc_info=True,
        )
    return str(getattr(settings, "CHAT_MODEL_NAME", "") or "")


def compaction_trigger_tokens(
    db: Any,
    session_id: uuid.UUID,
    *,
    model_name: str | None = None,
) -> int:
    """Window-relative trigger (DeepTutor-style budget, legacy ceiling).

    derived = min(max(256, window * HISTORY_BUDGET_RATIO),
                  HISTORY_PLAN_MAX_TOKENS); effective trigger is that
    derived budget capped at the historic fixed threshold, so small
    windows compact earlier while today's model keeps today's trigger.
    """
    resolved_model = (
        model_name
        if model_name is not None
        else resolve_session_model_name(db, session_id)
    )
    window = resolve_effective_context_window(model=resolved_model)
    ratio = float(getattr(settings, "HISTORY_BUDGET_RATIO", 0.35) or 0.35)
    cap = int(getattr(settings, "HISTORY_PLAN_MAX_TOKENS", 14000) or 14000)
    derived = min(max(256, int(window * ratio)), cap)
    legacy = int(getattr(settings, "HISTORY_SUMMARY_TRIGGER_TOKENS", 12000) or 12000)
    return min(derived, legacy)


# Private aliases for internal/legacy callers.
_resolve_session_model_name = resolve_session_model_name
_compaction_trigger_tokens = compaction_trigger_tokens
