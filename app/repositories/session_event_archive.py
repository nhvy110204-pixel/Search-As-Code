from __future__ import annotations

import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.session_event_archive import SessionEventArchive
from app.repositories.base import BaseRepository


class SessionEventArchiveRepository(
    BaseRepository[SessionEventArchive, None, None]
):
    def __init__(self, db: Session):
        super().__init__(SessionEventArchive, db)

    def list_complete_for_session(
        self,
        session_id: uuid.UUID,
        *,
        after_seq: int | None = None,
    ) -> list[SessionEventArchive]:
        stmt = select(SessionEventArchive).where(
            SessionEventArchive.session_id == session_id,
            SessionEventArchive.status == "complete",
        )
        if after_seq is not None:
            stmt = stmt.where(SessionEventArchive.seq_to > int(after_seq))
        stmt = stmt.order_by(SessionEventArchive.seq_from.asc())
        return list(self.db.execute(stmt).scalars().all())
