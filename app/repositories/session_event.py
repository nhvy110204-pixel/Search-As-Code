from __future__ import annotations

import uuid

from sqlalchemy import and_, or_, select
from sqlalchemy.orm import Session

from app.models.session_event import SessionEvent
from app.repositories.base import BaseRepository


class SessionEventRepository(BaseRepository[SessionEvent, None, None]):
    def __init__(self, db: Session):
        super().__init__(SessionEvent, db)

    def list_after_seq(
        self,
        session_id: uuid.UUID,
        *,
        after_seq: int = 0,
        run_id: uuid.UUID | None = None,
        limit: int = 200,
        include_archived_stubs: bool = True,
    ) -> list[SessionEvent]:
        stmt = (
            select(SessionEvent)
            .where(
                SessionEvent.session_id == session_id,
                SessionEvent.seq > int(after_seq or 0),
            )
            .order_by(SessionEvent.seq.asc())
            .limit(int(limit))
        )
        if run_id is not None:
            stmt = stmt.where(SessionEvent.run_id == run_id)
        if not include_archived_stubs:
            stmt = stmt.where(
                SessionEvent.payload["archived"].as_boolean().is_not(True)
            )
        return list(self.db.execute(stmt).scalars().all())

    def list_branch_messages(
        self, session_id: uuid.UUID, message_ids: list[str]
    ) -> list[SessionEvent]:
        if not message_ids:
            return []
        stmt = (
            select(SessionEvent)
            .where(
                SessionEvent.session_id == session_id,
                SessionEvent.event_type.in_(("message.user", "message.assistant")),
                SessionEvent.payload["message_id"].as_string().in_(message_ids),
            )
            .order_by(SessionEvent.seq.asc())
        )
        return list(self.db.execute(stmt).scalars().all())

    def list_for_runs(
        self,
        session_id: uuid.UUID,
        run_ids: list[uuid.UUID],
        event_types: tuple[str, ...],
    ) -> list[SessionEvent]:
        if not run_ids:
            return []
        stmt = (
            select(SessionEvent)
            .where(
                SessionEvent.session_id == session_id,
                SessionEvent.run_id.in_(run_ids),
                SessionEvent.event_type.in_(event_types),
            )
            .order_by(SessionEvent.seq.asc())
        )
        return list(self.db.execute(stmt).scalars().all())

    def list_checkpoints_for_messages(
        self, session_id: uuid.UUID, message_ids: list[str]
    ) -> list[SessionEvent]:
        if not message_ids:
            return []
        stmt = (
            select(SessionEvent)
            .where(
                SessionEvent.session_id == session_id,
                SessionEvent.event_type.in_(
                    ("history.checkpoint", "checkpoint.created", "compaction.checkpoint")
                ),
                SessionEvent.payload["covered_through_id"].as_string().in_(message_ids),
            )
            .order_by(SessionEvent.seq.asc())
        )
        return list(self.db.execute(stmt).scalars().all())

    def list_runless_events_between(
        self,
        session_id: uuid.UUID,
        *,
        seq_from: int,
        seq_to: int,
        event_types: tuple[str, ...],
    ) -> list[SessionEvent]:
        stmt = (
            select(SessionEvent)
            .where(
                SessionEvent.session_id == session_id,
                SessionEvent.run_id.is_(None),
                SessionEvent.seq >= int(seq_from),
                SessionEvent.seq <= int(seq_to),
                SessionEvent.event_type.in_(event_types),
            )
            .order_by(SessionEvent.seq.asc())
        )
        return list(self.db.execute(stmt).scalars().all())

    def list_recent_projector_events(
        self, session_id: uuid.UUID, *, event_types: tuple[str, ...], limit: int
    ) -> list[SessionEvent]:
        stmt = (
            select(SessionEvent)
            .where(
                SessionEvent.session_id == session_id,
                SessionEvent.event_type.in_(event_types),
            )
            .order_by(SessionEvent.seq.desc())
            .limit(max(1, int(limit)))
        )
        return list(self.db.execute(stmt).scalars().all())

    def list_heavy_payloads_before(
        self,
        cutoff,
        *,
        limit: int,
        after_created_at=None,
        after_id: uuid.UUID | None = None,
    ) -> list[SessionEvent]:
        stmt = select(SessionEvent).where(
            or_(
                SessionEvent.event_type.like("loop.%"),
                SessionEvent.event_type.like("tool.%"),
            ),
            SessionEvent.created_at < cutoff,
            SessionEvent.payload["archived"].as_boolean().is_not(True),
            SessionEvent.payload["purged"].as_boolean().is_not(True),
        )
        if after_created_at is not None and after_id is not None:
            stmt = stmt.where(
                or_(
                    SessionEvent.created_at > after_created_at,
                    and_(
                        SessionEvent.created_at == after_created_at,
                        SessionEvent.id > after_id,
                    ),
                )
            )
        stmt = stmt.order_by(SessionEvent.created_at, SessionEvent.id).limit(
            max(1, int(limit))
        )
        return list(self.db.execute(stmt).scalars().all())
