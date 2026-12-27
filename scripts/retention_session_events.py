"""Session event retention CLI (thin wrapper over the lifecycle service).

Runs the same logic as the Celery beat tasks
(``app/tasks/session_event_tasks.py``): cold-archive idle sessions to
sha256-verified gzip JSONL archives, strip heavy ``loop.*``/``tool.*``
payloads past retention, and — only with ``--delete-rows`` — delete event
rows of soft-deleted sessions past retention.

Dry-run is the DEFAULT (``--dry-run`` / ``--no-dry-run``). Usage from
``backend/``::

    .venv\\Scripts\\python.exe scripts/retention_session_events.py --help
    .venv\\Scripts\\python.exe scripts/retention_session_events.py          # dry-run report
    .venv\\Scripts\\python.exe scripts/retention_session_events.py --no-dry-run --delete-rows
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config.settings import settings  # noqa: E402
from app.core.database import SessionLocal  # noqa: E402
from app.services.chat.session_event_lifecycle import (  # noqa: E402
    archive_cold_sessions,
    purge_session_events,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Report counts without writing (default; use --no-dry-run to apply)",
    )
    parser.add_argument(
        "--cold-after-days",
        type=int,
        default=settings.SESSION_EVENT_COLD_AFTER_DAYS,
        help="Archive sessions idle longer than this many days",
    )
    parser.add_argument(
        "--payload-retention-days",
        type=int,
        default=settings.SESSION_EVENT_PAYLOAD_RETENTION_DAYS,
        help="Strip heavy payloads / delete soft-deleted rows older than this",
    )
    parser.add_argument(
        "--limit-sessions",
        type=int,
        default=100,
        help="Max cold sessions to archive in this run",
    )
    parser.add_argument(
        "--no-archive",
        action="store_true",
        help="Skip the cold-archive step",
    )
    parser.add_argument(
        "--delete-rows",
        action="store_true",
        help="Also delete event rows of soft-deleted sessions past retention",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    dry_run = bool(args.dry_run)
    with SessionLocal() as db:
        if not args.no_archive and settings.SESSION_EVENT_ARCHIVE_ENABLED:
            archived = archive_cold_sessions(
                db,
                cold_after_days=args.cold_after_days,
                limit_sessions=args.limit_sessions,
                dry_run=dry_run,
            )
            print(
                "archive: "
                f"scanned={archived['scanned']} "
                f"archived_sessions={archived['archived_sessions']} "
                f"would_archive_sessions={archived['would_archive_sessions']} "
                f"skipped_sessions={archived['skipped_sessions']} "
                f"errors={archived['errors']} "
                f"events_archived={archived['events_archived']} "
                f"bytes_archived={archived['bytes_archived']} "
                f"payloads_stripped={archived['payloads_stripped']}"
            )
        purged = purge_session_events(
            db,
            retention_days=args.payload_retention_days,
            dry_run=dry_run,
            delete_rows=bool(args.delete_rows),
        )
        print(
            "purge: "
            f"payloads_purged={purged['payloads_purged']} "
            f"candidates={purged['candidates']} "
            f"soft_deleted_sessions={purged['soft_deleted_sessions']} "
            f"rows_deleted={purged['rows_deleted']}"
        )
    prefix = "[dry-run] " if dry_run else ""
    print(f"{prefix}done delete_rows={bool(args.delete_rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
