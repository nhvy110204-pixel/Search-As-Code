from __future__ import annotations

import uuid
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session
from sse_starlette.sse import EventSourceResponse

from app.api.dependencies.auth import get_current_user
from app.config.settings import settings
from app.core.database import SessionLocal, get_db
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
from app.services.chat.session_event_service import list_session_events_for_owner
from app.services.chat.stream_state import stream_state_manager

router = APIRouter(prefix="/chat", tags=["Chat"])


session_events_router = APIRouter(tags=["Chat"])


class InteractionAnswerPayload(BaseModel):
    answer: str = ""
    decision: Literal["approved", "rejected", "revision_requested"] | None = None


@router.post("/interactions/{interaction_id}/answer")
async def answer_chat_interaction(
    interaction_id: str,
    payload: InteractionAnswerPayload,
    current_user: User = Depends(get_current_user),
):
    broker = get_interaction_broker()
    request: InteractionRequest | None = broker.get(interaction_id)
    if request is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Interaction not found or already answered",
        )
    if request.user_id and request.user_id != str(current_user.id):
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


@router.get("/interactions/pending-by-run/{run_id}")
async def get_pending_interaction_by_run(
    run_id: str,
    current_user: User = Depends(get_current_user),
):
    broker = get_interaction_broker()
    request: InteractionRequest | None = broker.get_by_run(run_id)
    if request is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No pending interaction for this run",
        )
    if request.user_id and request.user_id != str(current_user.id):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Interaction belongs to another user",
        )
    return request.to_dict()


@router.get("/interactions/pending-by-session/{session_id}")
async def get_pending_interaction_by_session(
    session_id: str,
    current_user: User = Depends(get_current_user),
):
    broker = get_interaction_broker()
    request: InteractionRequest | None = broker.get_by_session(session_id)
    if request is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No pending interaction for this session",
        )
    if request.user_id and request.user_id != str(current_user.id):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Interaction belongs to another user",
        )
    return request.to_dict()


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
    result = list_session_events_for_owner(
        db,
        session_id=session_id,
        user_id=current_user.id,
        run_id=run_id if isinstance(run_id, uuid.UUID) else None,
        assistant_message_id=(
            assistant_message_id if isinstance(assistant_message_id, uuid.UUID) else None
        ),
        after_seq=after_seq if isinstance(after_seq, int) else 0,
        limit=limit if isinstance(limit, int) else 200,
    )
    return result


@router.post("/stream/{run_id}/cancel", status_code=status.HTTP_204_NO_CONTENT)
def cancel_chat_stream(
    run_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    service: ChatStreamService = Depends(get_chat_stream_service),
):
    service.cancel_owned_run(run_id, current_user.id)
