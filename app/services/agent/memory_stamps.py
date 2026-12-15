"""L1 stamp writing helpers (M2).

Stamps are fire-and-forget: every public entry point swallows failures
after a warning so a memory bookkeeping problem can never fail a chat,
an ingestion, or a settings update.
"""
from __future__ import annotations

import logging
import re
import uuid

from sqlalchemy.orm import Session

from app.repositories.memory_event import MemoryEventRepository
from app.shared.enums import MemorySurface

logger = logging.getLogger(__name__)

_SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_-]{8,}"),
    re.compile(r"(?i)\b(bearer|api[_-]?key|password|passwd|secret|token)\s*[:=]\s*\S+"),
    re.compile(r"[A-Za-z0-9_-]{32,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"),  # JWT-ish
]


def sanitize_stamp_label(text: str, limit: int = 200) -> str:
    """One-line, secret-redacted label cut at a word boundary."""
    cleaned = " ".join(str(text or "").split())
    for pattern in _SECRET_PATTERNS:
        cleaned = pattern.sub("[MASKED]", cleaned)
    if len(cleaned) <= limit:
        return cleaned
    cut = cleaned[:limit]
    last_space = cut.rfind(" ")
    if last_space > limit // 2:
        cut = cut[:last_space]
    return cut.strip()


def insert_stamp(
    session: Session,
    *,
    user_id,
    surface: MemorySurface,
    label: str,
    project_id=None,
) -> dict | None:
    """Flush-only insert on an existing session; returns plain row data."""
    repo = MemoryEventRepository(session)
    row = repo.create_stamp(
        uuid.UUID(str(user_id)),
        surface,
        sanitize_stamp_label(label),
        project_id=uuid.UUID(str(project_id)) if project_id else None,
    )
    return {
        "id": str(row.id),
        "surface": row.surface.value,
        "label": row.label,
        "created_at": row.created_at.isoformat() if row.created_at else None,
    }


def _insert_stamp_commit(session: Session, user_id, surface_value, label, project_id) -> None:
    insert_stamp(
        session,
        user_id=user_id,
        surface=MemorySurface(surface_value),
        label=label,
        project_id=project_id,
    )
    session.commit()


async def record_stamp_async(
    *,
    user_id,
    surface: MemorySurface,
    label: str,
    project_id=None,
) -> None:
    """Async fire-and-forget stamp via run_db_task (own session)."""
    if not user_id:
        return
    try:
        from app.services.agent.runtime.db import run_db_task

        await run_db_task(
            _insert_stamp_commit,
            str(user_id),
            surface.value,
            sanitize_stamp_label(label),
            str(project_id) if project_id else None,
            operation="memory.stamp",
        )
    except Exception:
        logger.warning(
            "Failed to record L1 stamp surface=%s user_id=%s",
            surface.value, user_id, exc_info=True,
        )
