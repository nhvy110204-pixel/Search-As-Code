from typing import Any
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from app.models.chat_stream_event import ChatStreamEvent
from app.repositories.base import BaseRepository


class ChatStreamEventRepository(BaseRepository[ChatStreamEvent, None, None]):
    """Append-only durable journal of SSE events for chat stream runs."""

    def __init__(self, db: Session):
        super().__init__(ChatStreamEvent, db)

    def append_events(self, run_id: UUID, events: list[dict[str, Any]]) -> None:
        """Persist a batch of pumped ``{id, event, data}`` dicts.

        Idempotent on (run_id, seq): replaying an event that is already
        journaled (e.g. a legacy replay pumped again) is a no-op instead
        of a unique-constraint failure. Flushes only; the caller's Unit
        of Work commits.
        """
        rows: list[dict[str, Any]] = []
        for event in events:
            try:
                seq = int(event.get("id") or 0)
            except (TypeError, ValueError):
                continue
            if seq <= 0:
                continue
            rows.append(
                {
                    "run_id": run_id,
                    "seq": seq,
                    "event": str(event.get("event") or ""),
                    "data": str(event.get("data") or ""),
                }
            )
        if not rows:
            return
        stmt = (
            pg_insert(ChatStreamEvent)
            .values(rows)
            .on_conflict_do_nothing(index_elements=["run_id", "seq"])
        )
        self.db.execute(stmt)
        self.db.flush()

    def list_events_after(
        self, run_id: UUID, after_seq: int = 0, limit: int = 1000
    ) -> list[ChatStreamEvent]:
        stmt = (
            select(ChatStreamEvent)
            .where(
                ChatStreamEvent.run_id == run_id,
                ChatStreamEvent.seq > int(after_seq or 0),
            )
            .order_by(ChatStreamEvent.seq.asc())
            .limit(limit)
        )
        return list(self.db.execute(stmt).scalars().all())

    def max_seq(self, run_id: UUID) -> int:
        stmt = select(func.max(ChatStreamEvent.seq)).where(
            ChatStreamEvent.run_id == run_id
        )
        return int(self.db.scalar(stmt) or 0)
