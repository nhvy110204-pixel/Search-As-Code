"""Isolated DB store for compaction checkpoints (table + legacy metadata_)."""
from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from typing import Any

from app.config.settings import settings
from app.core.database import SessionLocal
from app.core.unit_of_work import UnitOfWork

logger = logging.getLogger(__name__)


def checkpoint_table_enabled() -> bool:
    return bool(getattr(settings, "HISTORY_CHECKPOINT_TABLE_ENABLED", False))


def legacy_checkpoint_payload(
    db: Any, session_id: uuid.UUID, version: str
) -> dict[str, Any] | None:
    row = UnitOfWork(db).chat_sessions.get_chat_session(session_id)
    meta = getattr(row, "metadata_", None) if row else None
    payload = meta.get("history_compaction") if isinstance(meta, dict) else None
    if not isinstance(payload, dict):
        return None
    if str(payload.get("version") or "") != str(version):
        return None
    if not str(payload.get("summary") or "").strip():
        return None
    if not str(payload.get("covered_through_id") or ""):
        return None
    return payload


def table_checkpoint_payload(row: Any, version: str) -> dict[str, Any] | None:
    if row is None:
        return None
    if str(getattr(row, "version", None) or "") != str(version):
        return None
    if not str(getattr(row, "summary", None) or "").strip():
        return None
    covered = getattr(row, "covered_through_id", None)
    if covered is None or not str(covered):
        return None
    try:
        covered_count = int(getattr(row, "covered_count", 0) or 0)
    except (TypeError, ValueError):
        covered_count = 0
    return {
        "summary": str(row.summary),
        "covered_through_id": str(covered),
        "covered_count": covered_count,
        "version": str(row.version),
    }


def apply_checkpoint_row(
    db: Any, session_id: uuid.UUID, version: str, payload: dict[str, Any]
) -> None:
    """Add-or-update the table row on ``db`` (no commit; caller owns it)."""
    raw_covered = payload.get("covered_through_id")
    if isinstance(raw_covered, uuid.UUID):
        covered_through_id = raw_covered
    else:
        covered_through_id = uuid.UUID(str(raw_covered))
    try:
        covered_count = int(payload.get("covered_count") or 0)
    except (TypeError, ValueError):
        covered_count = 0
    values = {
        "summary": str(payload.get("summary") or ""),
        "covered_through_id": covered_through_id,
        "covered_count": covered_count,
        "version": str(version),
    }
    UnitOfWork(db).chat_history_checkpoints.save_checkpoint(session_id, values)


def write_checkpoint_to_table(
    db: Any, session_id: uuid.UUID, version: str, payload: dict[str, Any]
) -> None:
    """Upsert via get-then-add/update + commit on the given (own) session.

    On failure (e.g. concurrent add hitting the PK), roll back that
    session and retry once as get-then-update.
    """
    try:
        apply_checkpoint_row(db, session_id, version, payload)
        db.commit()
    except Exception:
        try:
            db.rollback()
        except Exception:
            pass
        apply_checkpoint_row(db, session_id, version, payload)
        db.commit()


def read_compaction_checkpoint(
    session_factory: Any, session_id: uuid.UUID, version: str
) -> dict[str, Any] | None:
    """Read persisted checkpoint using a dedicated short-lived session."""
    factory = session_factory or SessionLocal
    try:
        with factory() as db:
            try:
                if checkpoint_table_enabled():
                    try:
                        table_row = UnitOfWork(
                            db
                        ).chat_history_checkpoints.get_for_session(session_id)
                    except Exception:
                        from app.observability.metrics import HISTORY_CHECKPOINT_IO_ERRORS_TOTAL

                        HISTORY_CHECKPOINT_IO_ERRORS_TOTAL.labels(
                            operation="read"
                        ).inc()
                        logger.debug(
                            "Checkpoint table read failed; falling back to legacy",
                            exc_info=True,
                        )
                        try:
                            db.rollback()
                        except Exception:
                            pass
                        table_row = None
                    payload = table_checkpoint_payload(table_row, version)
                    if payload is not None:
                        return payload
                    legacy = legacy_checkpoint_payload(db, session_id, version)
                    if legacy is None:
                        return None
                    try:
                        write_checkpoint_to_table(db, session_id, version, legacy)
                    except Exception:
                        from app.observability.metrics import HISTORY_CHECKPOINT_IO_ERRORS_TOTAL

                        HISTORY_CHECKPOINT_IO_ERRORS_TOTAL.labels(
                            operation="write"
                        ).inc()
                        logger.debug(
                            "Compaction checkpoint migrate-on-read failed",
                            exc_info=True,
                        )
                        try:
                            db.rollback()
                        except Exception:
                            pass
                    return legacy
                return legacy_checkpoint_payload(db, session_id, version)
            except Exception:
                from app.observability.metrics import HISTORY_CHECKPOINT_IO_ERRORS_TOTAL

                HISTORY_CHECKPOINT_IO_ERRORS_TOTAL.labels(
                    operation="read"
                ).inc()
                logger.debug("Compaction checkpoint read failed", exc_info=True)
                try:
                    db.rollback()
                except Exception:
                    pass
                return None
    except Exception:
        from app.observability.metrics import HISTORY_CHECKPOINT_IO_ERRORS_TOTAL

        HISTORY_CHECKPOINT_IO_ERRORS_TOTAL.labels(operation="read").inc()
        logger.debug("Compaction checkpoint read failed", exc_info=True)
        return None


def write_compaction_checkpoint(
    session_factory: Any,
    session_id: uuid.UUID,
    version: str,
    payload: dict[str, Any],
) -> None:
    """Persist the checkpoint using a dedicated short-lived session."""
    factory = session_factory or SessionLocal
    try:
        with factory() as db:
            try:
                if checkpoint_table_enabled():
                    write_checkpoint_to_table(db, session_id, version, payload)
                    return
                row = UnitOfWork(db).chat_sessions.get_chat_session(session_id)
                if row is None:
                    return
                meta = dict(row.metadata_) if isinstance(row.metadata_, dict) else {}
                meta["history_compaction"] = {
                    **payload,
                    "version": str(version),
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                }
                row.metadata_ = meta
                db.commit()
            except Exception:
                from app.observability.metrics import HISTORY_CHECKPOINT_IO_ERRORS_TOTAL

                HISTORY_CHECKPOINT_IO_ERRORS_TOTAL.labels(
                    operation="write"
                ).inc()
                logger.debug("Compaction checkpoint write failed", exc_info=True)
                try:
                    db.rollback()
                except Exception:
                    pass
    except Exception:
        from app.observability.metrics import HISTORY_CHECKPOINT_IO_ERRORS_TOTAL

        HISTORY_CHECKPOINT_IO_ERRORS_TOTAL.labels(operation="write").inc()
        logger.debug("Compaction checkpoint write failed", exc_info=True)
