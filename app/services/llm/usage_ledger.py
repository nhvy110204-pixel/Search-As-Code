"""Durable per-call LLM usage ledger (DeepTutor usage-ledger parity).

Persists a run's collected ``TokenUsageRecord`` rows into
``llm_usage_calls`` at run end. Only identifiers and numeric measurements
are stored — never prompts, responses, credentials, or endpoint URLs.
Fail-safe by design: any failure is logged and swallowed so accounting
can never break a chat stream.
"""

from __future__ import annotations

import logging
import uuid
from typing import Any

from app.models.llm_usage_call import LlmUsageCall
from app.services.agent.runtime.db import run_db_task

logger = logging.getLogger(__name__)


def _insert_records(session, rows: list[dict[str, Any]]) -> None:
    # run_db_task injects the session as the first argument and closes it.
    if not rows:
        return
    session.add_all([LlmUsageCall(**row) for row in rows])
    session.commit()


def _uuid(value: Any) -> uuid.UUID | None:
    if value is None:
        return None
    if isinstance(value, uuid.UUID):
        return value
    try:
        return uuid.UUID(str(value))
    except (TypeError, ValueError):
        return None


async def persist_usage_records(
    records: list[dict[str, Any]],
    *,
    run_id: Any = None,
    session_id: Any = None,
    user_id: Any = None,
    project_id: Any = None,
) -> bool:
    """Insert one ledger row per collected record; False on any failure."""
    if not records:
        return False
    rows: list[dict[str, Any]] = []
    for record in records:
        try:
            rows.append(
                {
                    "run_id": _uuid(run_id),
                    "session_id": _uuid(session_id),
                    "user_id": _uuid(user_id),
                    "project_id": _uuid(project_id),
                    "node": str(record.get("node") or "unknown")[:100],
                    "provider": str(record.get("provider") or "")[:50],
                    "model": str(record.get("model") or "")[:100],
                    "status": str(record.get("status") or "ok")[:20],
                    "input_tokens": int(record.get("input_tokens") or 0),
                    "output_tokens": int(record.get("output_tokens") or 0),
                    "cached_tokens": int(record.get("cached_tokens") or 0),
                    "duration_ms": (
                        int(record["duration_ms"])
                        if record.get("duration_ms") is not None
                        else None
                    ),
                }
            )
        except Exception:
            logger.warning("Skipping malformed usage ledger record", exc_info=True)
    if not rows:
        return False
    try:
        await run_db_task(_insert_records, rows, operation="usage_ledger.insert")
        return True
    except Exception:
        logger.warning("Failed to persist usage ledger rows", exc_info=True)
        return False


__all__ = ["persist_usage_records"]
