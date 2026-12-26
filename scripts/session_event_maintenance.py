"""Backfill one session or export an archive. Defaults to dry-run for backfill."""
from __future__ import annotations

import argparse
import gzip
import json
import uuid
from datetime import datetime, timedelta, timezone

from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session

from app.config.settings import settings
from app.models.chat_message import ChatMessage
from app.models.chat_stream_run import ChatStreamRun
from app.models.session_event import SessionEvent
from app.services.chat.session_events import append_session_events
from app.shared.enums import MessageStatus


def backfill(db: Session, session_id: uuid.UUID, apply: bool) -> int:
    messages = list(db.scalars(select(ChatMessage).where(
        ChatMessage.session_id == session_id,
        ChatMessage.status == MessageStatus.COMPLETED,
        ChatMessage.is_deleted.is_(False),
    ).order_by(ChatMessage.created_at, ChatMessage.id)))
    existing = set()
    for event in db.scalars(select(SessionEvent).where(SessionEvent.session_id == session_id)):
        if event.event_type in ("message.user", "message.assistant") and isinstance(
            (event.payload or {}).get("content"), str
        ):
            existing.add(str(event.payload.get("message_id")))
    runs = {}
    for run in db.scalars(select(ChatStreamRun).where(ChatStreamRun.session_id == session_id)):
        for message_id in (run.user_message_id, run.assistant_message_id):
            if message_id:
                runs[message_id] = run.id
    count = 0
    for message in messages:
        if str(message.id) in existing or message.role.value not in ("user", "assistant"):
            continue
        count += 1
        if apply:
            append_session_events(db, session_id=session_id, run_id=runs.get(message.id), events=[{
                "schema_version": 2,
                "event_type": f"message.{message.role.value}",
                "payload": {"message_id": str(message.id), "content": message.content or "",
                            "backfilled": True},
            }])
    return count


def export_archive(db: Session, session_id: uuid.UUID, days: int, output: str) -> int:
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    rows = db.scalars(select(SessionEvent).where(
        SessionEvent.session_id == session_id, SessionEvent.created_at < cutoff,
    ).order_by(SessionEvent.seq)).yield_per(500)
    count = 0
    # Exclusive creation prevents overwriting an existing archive.
    with open(output, "xb") as raw, gzip.GzipFile(fileobj=raw, mode="wb") as archive:
        for row in rows:
            record = {"id": str(row.id), "session_id": str(row.session_id),
                      "run_id": str(row.run_id) if row.run_id else None,
                      "seq": row.seq, "event_type": row.event_type,
                      "schema_version": row.schema_version, "payload": row.payload,
                      "created_at": row.created_at.isoformat()}
            archive.write((json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8"))
            count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    fill = sub.add_parser("backfill")
    fill.add_argument("session_id", type=uuid.UUID)
    fill.add_argument("--apply", action="store_true")
    archive = sub.add_parser("archive")
    archive.add_argument("session_id", type=uuid.UUID)
    archive.add_argument("--older-than-days", type=int, required=True)
    archive.add_argument("--output", required=True)
    stats = sub.add_parser("stats")
    stats.add_argument("session_id", type=uuid.UUID)
    args = parser.parse_args()
    engine = create_engine(settings.DATABASE_URL)
    with Session(engine) as db:
        if args.command == "backfill":
            count = backfill(db, args.session_id, args.apply)
            if args.apply:
                db.commit()
            print(f"{'Written' if args.apply else 'Would write'} {count} messages")
        elif args.command == "archive":
            if args.older_than_days < 1:
                parser.error("--older-than-days must be positive")
            print(f"Archived {export_archive(db, args.session_id, args.older_than_days, args.output)} events")
        else:
            for event_type, count in db.execute(select(
                SessionEvent.event_type, func.count()
            ).where(SessionEvent.session_id == args.session_id).group_by(
                SessionEvent.event_type
            ).order_by(SessionEvent.event_type)):
                print(f"{event_type}: {count}")
    engine.dispose()


if __name__ == "__main__":
    main()
