"""Backfill ``chat_history_checkpoints`` from legacy session metadata.

Scans ``ChatSession.metadata_["history_compaction"]`` in batches of 500 and
upserts each valid payload into the dedicated checkpoint table (phase 2 of
``docs/compaction-checkpoint-prod-plan.md``). Idempotent: re-running updates
the same one row per session. ``--dry-run`` writes nothing.

Usage (from ``backend/``):  .venv\\Scripts\\python.exe scripts/backfill_history_checkpoints.py [--dry-run]
"""

from __future__ import annotations

import argparse
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sqlalchemy import select  # noqa: E402

from app.config.settings import settings  # noqa: E402
from app.core.database import SessionLocal  # noqa: E402
from app.models.chat_history_checkpoint import ChatHistoryCheckpoint  # noqa: E402
from app.models.chat_session import ChatSession  # noqa: E402

BATCH_SIZE = 500
MAX_SUMMARY_CHARS = 16000


def _parse_payload(payload: object) -> dict | None:
    """Normalized checkpoint values, or ``None`` when the legacy payload is invalid."""
    if not isinstance(payload, dict):
        return None
    summary = payload.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        return None
    if len(summary) > MAX_SUMMARY_CHARS:
        return None
    try:
        covered_through_id = uuid.UUID(str(payload.get("covered_through_id")))
    except (TypeError, ValueError):
        return None
    try:
        covered_count = int(payload.get("covered_count") or 0)
    except (TypeError, ValueError):
        covered_count = 0
    version = str(
        payload.get("version")
        or getattr(settings, "HISTORY_COMPACTION_PROMPT_VERSION", "v1")
        or "v1"
    )
    return {
        "summary": summary,
        "covered_through_id": covered_through_id,
        "covered_count": covered_count,
        "version": version,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Report counts without writing")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()
    batch_size = max(1, args.batch_size)

    scanned = inserted = updated = skipped_invalid = 0
    offset = 0
    with SessionLocal() as db:
        while True:
            stmt = (
                select(ChatSession)
                .where(ChatSession.metadata_.has_key("history_compaction"))
                .order_by(ChatSession.id)
                .limit(batch_size)
                .offset(offset)
            )
            rows = db.execute(stmt).scalars().all()
            if not rows:
                break
            for row in rows:
                scanned += 1
                meta = row.metadata_ if isinstance(row.metadata_, dict) else {}
                values = _parse_payload(meta.get("history_compaction"))
                if values is None:
                    skipped_invalid += 1
                    continue
                existing = db.get(ChatHistoryCheckpoint, row.id)
                if existing is None:
                    inserted += 1
                    if not args.dry_run:
                        db.add(ChatHistoryCheckpoint(session_id=row.id, **values))
                else:
                    updated += 1
                    if not args.dry_run:
                        for field, value in values.items():
                            setattr(existing, field, value)
            if not args.dry_run:
                db.commit()
            offset += batch_size

    prefix = "[dry-run] " if args.dry_run else ""
    print(
        f"{prefix}scanned={scanned} inserted={inserted} updated={updated} "
        f"skipped_invalid={skipped_invalid}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
