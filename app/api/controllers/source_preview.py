from __future__ import annotations

from io import BytesIO
import logging
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.api.dependencies.auth import get_current_user
from app.core.database import get_db
from app.core.unit_of_work import UnitOfWork
from app.models.user import User
from app.schemas.dto.source import CitationPreviewResponse
from app.services.rag.source_preview import (
    SourceAssetError,
    SourceDigestMismatchError,
    SourceForbiddenError,
    SourceLocatorError,
    SourceNotFoundError,
    SourcePreviewService,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/source-preview", tags=["Source Preview"])


def get_source_preview_service(
    db: Session = Depends(get_db),
) -> SourcePreviewService:
    return SourcePreviewService(UnitOfWork(db))


def _http_error(error: Exception) -> HTTPException:
    cause = error.__cause__ if isinstance(error, RuntimeError) else error
    if isinstance(cause, SourceForbiddenError):
        return HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(cause))
    if isinstance(cause, SourceNotFoundError):
        return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(cause))
    if isinstance(cause, SourceDigestMismatchError):
        return HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(cause))
    if isinstance(cause, (SourceLocatorError, SourceAssetError)):
        return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(cause))
    raise error


def _parse_crop(value: str | None) -> tuple[float, float, float, float] | None:
    if value is None:
        return None
    try:
        coordinates = tuple(float(item.strip()) for item in value.split(","))
    except (RuntimeError, ValueError) as error:
        raise SourceLocatorError("crop must contain four numeric coordinates") from error
    if len(coordinates) != 4:
        raise SourceLocatorError("crop must contain four numeric coordinates")
    return coordinates


@router.get(
    "/documents/{document_id}/pages/{page_index}",
    response_class=StreamingResponse,
)
def get_source_page(
    document_id: UUID,
    page_index: int,
    source_digest: str = Query(...),
    crop: str | None = Query(None, description="Normalized crop x0,y0,x1,y1"),
    dpi: int = Query(144, ge=36, le=300),
    current_user: User = Depends(get_current_user),
    service: SourcePreviewService = Depends(get_source_preview_service),
) -> StreamingResponse:
    try:
        normalized_crop = _parse_crop(crop)
        asset = service.render_page(
            document_id=document_id,
            user_id=current_user.id,
            source_digest=source_digest,
            page_index=page_index,
            crop=normalized_crop,
            dpi=dpi,
        )
    except (RuntimeError, ValueError) as error:
        raise _http_error(error) from error
    return StreamingResponse(
        BytesIO(asset.data),
        media_type=asset.mime_type,
        headers={
            "Cache-Control": "private, max-age=3600",
            "X-Source-Digest": asset.source_digest,
            "X-Source-Page-Index": str(asset.page_index),
        },
    )


@router.get(
    "/citations/{document_id}/{chunk_id}",
    response_model=CitationPreviewResponse,
)
def get_citation_preview(
    document_id: UUID,
    chunk_id: UUID,
    source_digest: str = Query(...),
    dpi: int = Query(144, ge=36, le=300),
    current_user: User = Depends(get_current_user),
    service: SourcePreviewService = Depends(get_source_preview_service),
) -> CitationPreviewResponse:
    try:
        response, _ = service.citation_preview(
            document_id=document_id,
            chunk_id=chunk_id,
            user_id=current_user.id,
            source_digest=source_digest,
            dpi=dpi,
        )
        return response
    except (RuntimeError, ValueError) as error:
        raise _http_error(error) from error
