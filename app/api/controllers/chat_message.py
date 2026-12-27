import uuid
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.exc import IntegrityError

from app.api.dependencies.auth import get_current_user
from app.core.database import get_db
from app.core.unit_of_work import UnitOfWork
from app.models.user import User
from app.schemas.dto.chat_message import (
    ChatMessageCreate,
    ChatMessageListResponse,
    ChatMessageResponse,
    ChatMessageUpdate,
)
from app.services.chat.chat_message import ChatMessageService, serialize_chat_message
from app.shared.enums import MessageRole

router = APIRouter(prefix="/chat-messages", tags=["Chat Messages"])


def get_chat_message_service(db=Depends(get_db)):
    with UnitOfWork(db) as uow:
        yield ChatMessageService(repository=uow.chat_messages)


@router.post("/", response_model=ChatMessageResponse, status_code=status.HTTP_201_CREATED)
def create_chat_message(
    payload: ChatMessageCreate,
    current_user: User = Depends(get_current_user),
    service: ChatMessageService = Depends(get_chat_message_service),
):
    if not service.session_is_owned(payload.session_id, current_user.id):
        raise HTTPException(status_code=404, detail="Chat session not found")
    if payload.parent_id and not service.parent_belongs_to_session(payload.parent_id, payload.session_id):
        raise HTTPException(status_code=400, detail="Parent message is invalid")
    try:
        return service.create(payload)
    except IntegrityError as exc:
        raise HTTPException(status_code=400, detail="Chat message creation failed") from exc


@router.get("/{message_id}", response_model=ChatMessageResponse)
def get_chat_message(
    message_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    service: ChatMessageService = Depends(get_chat_message_service),
):
    message = service.get_owned(message_id, current_user.id)
    if not message:
        raise HTTPException(status_code=404, detail="Chat message not found")
    return serialize_chat_message(message)


@router.get("/", response_model=ChatMessageListResponse)
def list_chat_messages(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    session_id: Optional[uuid.UUID] = Query(None),
    role: Optional[MessageRole] = Query(None),
    current_user: User = Depends(get_current_user),
    service: ChatMessageService = Depends(get_chat_message_service),
):
    if session_id is None:
        raise HTTPException(status_code=400, detail="session_id is required")
    if not service.session_is_owned(session_id, current_user.id):
        raise HTTPException(status_code=404, detail="Chat session not found")
    filters = {"session_id": session_id}
    if role is not None:
        filters["role"] = role
    return service.get_owned_messages_paginated(
        user_id=current_user.id, page=page, page_size=page_size, filters=filters
    )


@router.put("/{message_id}", response_model=ChatMessageResponse)
def update_chat_message(
    message_id: uuid.UUID,
    payload: ChatMessageUpdate,
    current_user: User = Depends(get_current_user),
    service: ChatMessageService = Depends(get_chat_message_service),
):
    if not service.get_owned(message_id, current_user.id):
        raise HTTPException(status_code=404, detail="Chat message not found")
    message = service.update(id=message_id, obj_in=payload)
    if not message:
        raise HTTPException(status_code=404, detail="Chat message not found")
    return message


@router.delete("/{message_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_chat_message(
    message_id: uuid.UUID,
    hard: bool = Query(False, description="True để xóa cứng khỏi DB, False để soft delete"),
    current_user: User = Depends(get_current_user),
    service: ChatMessageService = Depends(get_chat_message_service),
):
    if not service.get_owned(message_id, current_user.id):
        raise HTTPException(status_code=404, detail="Chat message not found")
    if not service.delete(id=message_id, hard=hard):
        raise HTTPException(status_code=404, detail="Chat message not found")
    return None
