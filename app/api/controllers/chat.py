from __future__ import annotations

import uuid
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session
from sse_starlette.sse import EventSourceResponse

from app.api.dependencies.auth import get_current_user
from app.config.settings import settings
from app.core.database import SessionLocal, get_db
from app.models.chat_session import ChatSession
from app.models.user import User
from app.schemas.dto.chat import ChatStreamRequest, SessionEventsResponse
from app.services.agent.commands import list_commands
from app.services.agent.runtime.interaction import (
    InteractionAnswer,
    InteractionRequest,
    get_interaction_broker,
)
from app.services.chat.providers import ChatCompletionProvider, OpenAIChatCompletionProvider
from app.services.chat.stream import ChatStreamService
from app.services.chat.stream_state import stream_state_manager

router = APIRouter(prefix="/chat", tags=["Chat"])
# Session-scoped reads live under /chat-sessions/... (the chat-session
# controller's prefix); kept in this module because the log is written by
# the chat settle path. Registered alongside the chat-session router.
session_events_router = APIRouter(tags=["Chat"])


class InteractionAnswerPayload(BaseModel):
    """Body of ``POST /chat/interactions/{id}/answer``.

    ``decision`` is the structured choice of the takeover panels
    (``approved`` / ``rejected`` for a plan review); ``answer`` is the
    free-form text the model receives back for its question.
    """

    answer: str = ""
    decision: Literal["approved", "rejected"] | None = None


@router.post("/interactions/{interaction_id}/answer")
async def answer_chat_interaction(
    interaction_id: str,
    payload: InteractionAnswerPayload,
    current_user: User = Depends(get_current_user),
):
    """Lát J: the only way a paused turn continues.

    The waiting turn holds the SSE connection open; this endpoint delivers
    the user's answer to the pending interaction, which wakes the run
    without re-running anything.
    """
    broker = get_interaction_broker()
    request: InteractionRequest | None = broker.get(interaction_id)
    if request is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Interaction not found or already answered",
        )
    if request.user_id and request.user_id != str(current_user.id):
        # Never let one user answer another user's turn.
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Interaction belongs to another user",
        )
    accepted = broker.answer(
        interaction_id,
        InteractionAnswer(
            answer=(payload.answer or "").strip(),
            decision=payload.decision,
            answered_by=str(current_user.id),
        ),
    )
    if not accepted:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Interaction already answered",
        )
    return {"status": "answered", "interaction_id": interaction_id}


def get_chat_completion_provider() -> ChatCompletionProvider:
    try:
        return OpenAIChatCompletionProvider()
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))


def get_chat_stream_service(
    db: Session = Depends(get_db),
    provider: ChatCompletionProvider = Depends(get_chat_completion_provider),
) -> ChatStreamService:
    return ChatStreamService(
        db=db,
        provider=provider,
        session_factory=SessionLocal,
    )


@router.get("/commands")
def list_chat_commands(
    current_user: User = Depends(get_current_user),
):
    """Slice G: backend-owned command menu (available + beta placeholders)."""
    return list_commands()


@router.post("/stream")
async def stream_chat(
    payload: ChatStreamRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    service: ChatStreamService = Depends(get_chat_stream_service),
):
    prepared = await service.prepare_stream(payload, current_user)

    return EventSourceResponse(
        service.stream_events(prepared, request.is_disconnected),
        ping=settings.CHAT_STREAM_PING_SECONDS,
        send_timeout=settings.CHAT_STREAM_SEND_TIMEOUT_SECONDS,
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )



@session_events_router.get(
    "/chat-sessions/{session_id}/events", response_model=SessionEventsResponse
)
def list_session_events(
    session_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    run_id: uuid.UUID | None = Query(None),
    assistant_message_id: uuid.UUID | None = Query(None),
    after_seq: int = Query(0, ge=0),
    limit: int = Query(200, ge=1, le=1000),
):
    """Session event log v1 (shadow): one session's events in seq order.

    Ownership mirrors the chat-session controller: a session that does not
    exist or belongs to another user is a 404 (never a 403, so existence
    is not leaked).
    """
    session = db.execute(
        select(ChatSession).where(
            ChatSession.id == session_id,
            ChatSession.user_id == current_user.id,
        )
    ).scalars().first()
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Chat session not found",
        )
    from app.services.chat.session_events import list_session_events as _list_events
    if isinstance(assistant_message_id, uuid.UUID):
        from app.models.chat_stream_run import ChatStreamRun
        matching_run = db.execute(
            select(ChatStreamRun.id).where(
                ChatStreamRun.session_id == session_id,
                ChatStreamRun.assistant_message_id == assistant_message_id,
            ).order_by(ChatStreamRun.created_at.desc()).limit(1)
        ).scalar_one_or_none()
        if matching_run is None or (isinstance(run_id, uuid.UUID) and run_id != matching_run):
            return {"session_id": session_id, "events": []}
        run_id = matching_run

    # Direct (non-FastAPI) calls see the Query() defaults; normalise so the
    # handler is testable without the framework plumbing.
    rows = _list_events(
        db,
        session_id=session_id,
        run_id=run_id if isinstance(run_id, uuid.UUID) else None,
        after_seq=after_seq if isinstance(after_seq, int) else 0,
        limit=limit if isinstance(limit, int) else 200,
    )
    return {
        "session_id": session_id,
        "events": [
            {
                "seq": row.seq,
                "event_type": row.event_type,
                "run_id": row.run_id,
                "payload": row.payload or {},
                "created_at": row.created_at,
            }
            for row in rows
        ],
    }


@router.post("/stream/{run_id}/cancel", status_code=status.HTTP_204_NO_CONTENT)
def cancel_chat_stream(
    run_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    service: ChatStreamService = Depends(get_chat_stream_service),
):
    """
    Đánh dấu hủy một luồng stream đang hoạt động từ xa (phân tán).
    """
    service.cancel_owned_run(run_id, current_user.id)
