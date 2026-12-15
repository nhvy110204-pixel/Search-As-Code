import logging
import uuid
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.api.dependencies.auth import get_current_user
from app.core.audit import log_audit_event
from app.core.database import get_db
from app.core.unit_of_work import UnitOfWork
from app.models.user import User
from app.schemas.dto.memory import (
    UserMemoryListResponseDTO,
    UserMemoryResponseDTO,
    UserMemoryUpdateRequestDTO,
)
from app.services.agent.memory_service import MemoryService
from app.shared.enums import MemoryLayer

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/memories", tags=["Memories"])


def _audit(db: Session, current_user: User, request: Request, action: str, memory_id: uuid.UUID, project_id=None) -> None:
    """Audit user-initiated memory changes. Never logs memory content."""
    client_ip = request.client.host if request.client else None
    user_agent = request.headers.get("user-agent") if request else None
    with UnitOfWork(db) as uow:
        log_audit_event(
            uow,
            user_id=current_user.id,
            project_id=uuid.UUID(str(project_id)) if project_id else None,
            action=action,
            status="success",
            context={"memory_id": str(memory_id)},
            ip_address=client_ip,
            user_agent=user_agent,
        )


@router.get("", response_model=UserMemoryListResponseDTO)
async def list_memories(
    request: Request,
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    project_id: Optional[uuid.UUID] = Query(None),
    layer: Optional[MemoryLayer] = Query(None),
    is_active: Optional[bool] = Query(None),
    current_user: User = Depends(get_current_user),
):
    """List the caller's memories (ownership enforced in the service query)."""
    items, total = await MemoryService.list_memories(
        current_user.id,
        project_id=project_id,
        layer=layer,
        is_active=is_active,
        skip=(page - 1) * page_size,
        limit=page_size,
    )
    return UserMemoryListResponseDTO(
        items=[UserMemoryResponseDTO(**item) for item in items],
        total=total,
        page=page,
        page_size=page_size,
    )


@router.patch("/{memory_id}", response_model=UserMemoryResponseDTO)
async def update_memory(
    memory_id: uuid.UUID,
    payload: UserMemoryUpdateRequestDTO,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Edit a memory's content (re-embeds and re-syncs Qdrant in the service).

    Rows belonging to another user return 404, same as missing rows.
    """
    try:
        updated = await MemoryService.update_memory(
            user_id=current_user.id,
            memory_id=memory_id,
            content=payload.content,
        )
    except IntegrityError:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An identical active memory already exists",
        )
    if updated is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Memory not found")
    _audit(db, current_user, request, "memory.update", memory_id, updated.get("project_id"))
    return UserMemoryResponseDTO(**updated)


@router.delete("/{memory_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_memory(
    memory_id: uuid.UUID,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Hard-delete a memory from Postgres and Qdrant (404 when not owned)."""
    deleted = await MemoryService.delete_memory(
        user_id=current_user.id,
        memory_id=memory_id,
    )
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Memory not found")
    _audit(db, current_user, request, "memory.delete", memory_id)
    return None
