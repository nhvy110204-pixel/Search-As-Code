from __future__ import annotations

import uuid

from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from app.core.logger import service_boundary
from app.core.unit_of_work import UnitOfWork
from app.services.chat.event_projector import list_session_events_with_archives


@service_boundary("List Session Events")
def list_session_events_for_owner(
    db: Session,
    *,
    session_id: uuid.UUID,
    user_id: uuid.UUID,
    run_id: uuid.UUID | None = None,
    assistant_message_id: uuid.UUID | None = None,
    after_seq: int = 0,
    limit: int = 200,
) -> dict:
    with UnitOfWork(db, read_only=True) as uow:
        if uow.chat_sessions.get_for_owner(session_id, user_id) is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Chat session not found",
            )

        if assistant_message_id is not None:
            matching_run = uow.chat_stream_runs.get_latest_for_assistant_message(
                session_id, assistant_message_id
            )
            if matching_run is None or (
                run_id is not None and run_id != matching_run.id
            ):
                return {"session_id": session_id, "events": []}
            run_id = matching_run.id

    events = list_session_events_with_archives(
        db,
        session_id,
        run_id=run_id,
        after_seq=after_seq,
        limit=limit,
    )
    return {"session_id": session_id, "events": events}
