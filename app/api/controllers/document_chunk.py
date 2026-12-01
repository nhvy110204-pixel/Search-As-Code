import uuid
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query

from app.api.dependencies.auth import get_current_user
from app.core.database import get_db
from app.core.unit_of_work import UnitOfWork
from app.models.user import User
from app.schemas.dto.document_chunk import DocumentChunkListResponse, DocumentChunkResponse
from app.services.document.document_chunk import DocumentChunkService

router = APIRouter(prefix="/document-chunks", tags=["Document Chunks"])


def get_document_chunk_service(db=Depends(get_db)):
    with UnitOfWork(db, read_only=True) as uow:
        yield DocumentChunkService(repository=uow.document_chunks)


@router.get("/{chunk_id}", response_model=DocumentChunkResponse)
def get_document_chunk(
    chunk_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    service: DocumentChunkService = Depends(get_document_chunk_service),
):
    chunk = service.get_owned(chunk_id, current_user.id)
    if not chunk:
        raise HTTPException(status_code=404, detail="Chunk not found")
    return chunk


@router.get("/", response_model=DocumentChunkListResponse)
def list_document_chunks(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    document_id: Optional[uuid.UUID] = Query(None),
    current_user: User = Depends(get_current_user),
    service: DocumentChunkService = Depends(get_document_chunk_service),
):
    filters = {"document_id": document_id} if document_id else None
    return service.get_owned_chunks_paginated(
        user_id=current_user.id,
        page=page,
        page_size=page_size,
        filters=filters,
    )
