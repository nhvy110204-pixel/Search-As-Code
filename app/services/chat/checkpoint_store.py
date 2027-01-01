from __future__ import annotations

import logging
import uuid
from typing import Any

from app.core.database import SessionLocal
from app.core.unit_of_work import UnitOfWork
from app.observability.metrics import HISTORY_CHECKPOINT_IO_ERRORS_TOTAL

logger = logging.getLogger(__name__)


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
    factory = session_factory or SessionLocal
    try:
        with factory() as db:
            try:
                table_row = UnitOfWork(
                    db
                ).chat_history_checkpoints.get_for_session(session_id)
            except Exception:
                HISTORY_CHECKPOINT_IO_ERRORS_TOTAL.labels(
                    operation="read"
                ).inc()
                logger.debug(
                    "Compaction checkpoint table read failed", exc_info=True
                )
                try:
                    db.rollback()
                except Exception:
                    pass
                return None
            return table_checkpoint_payload(table_row, version)
    except Exception:
        HISTORY_CHECKPOINT_IO_ERRORS_TOTAL.labels(operation="read").inc()
        logger.debug("Compaction checkpoint read failed", exc_info=True)
        return None


def write_compaction_checkpoint(
    session_factory: Any,
    session_id: uuid.UUID,
    version: str,
    payload: dict[str, Any],
) -> None:
    factory = session_factory or SessionLocal
    try:
        with factory() as db:
            try:
                write_checkpoint_to_table(db, session_id, version, payload)
            except Exception:
                HISTORY_CHECKPOINT_IO_ERRORS_TOTAL.labels(
                    operation="write"
                ).inc()
                logger.debug("Compaction checkpoint write failed", exc_info=True)
                try:
                    db.rollback()
                except Exception:
                    pass
    except Exception:
        HISTORY_CHECKPOINT_IO_ERRORS_TOTAL.labels(operation="write").inc()
        logger.debug("Compaction checkpoint write failed", exc_info=True)
