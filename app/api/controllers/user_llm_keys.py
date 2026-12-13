from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy.orm import Session

from app.api.dependencies.auth import get_current_user
from app.core.database import get_db
from app.core.unit_of_work import UnitOfWork
from app.models.user import User
from app.schemas.dto.user_llm_key import UserLLMKeyCreate, UserLLMKeyResponse, UserLLMKeyUpdate
from app.services.user.user_llm_key_service import UserLLMKeyService

router = APIRouter(prefix="/llm-keys", tags=["LLM Keys"])


def get_user_llm_key_service(db: Session = Depends(get_db)):
    with UnitOfWork(db) as uow:
        yield UserLLMKeyService(repository=uow.user_llm_keys, uow=uow)


@router.get("/", response_model=list[UserLLMKeyResponse])
def list_llm_keys(
    current_user: User = Depends(get_current_user),
    service: UserLLMKeyService = Depends(get_user_llm_key_service),
):
    return service.list_for_user(current_user.id)


@router.post("/", response_model=UserLLMKeyResponse, status_code=status.HTTP_201_CREATED)
def create_llm_key(
    payload: UserLLMKeyCreate,
    current_user: User = Depends(get_current_user),
    service: UserLLMKeyService = Depends(get_user_llm_key_service),
):
    return service.create(current_user.id, payload)


@router.patch("/{key_id}", response_model=UserLLMKeyResponse)
def update_llm_key(
    key_id: UUID,
    payload: UserLLMKeyUpdate,
    current_user: User = Depends(get_current_user),
    service: UserLLMKeyService = Depends(get_user_llm_key_service),
):
    return service.update(current_user.id, key_id, payload)


@router.post("/{key_id}/discover-models", response_model=UserLLMKeyResponse)
async def refresh_discovered_models(
    key_id: UUID,
    current_user: User = Depends(get_current_user),
    service: UserLLMKeyService = Depends(get_user_llm_key_service),
):
    return await service.refresh_discovered_models(current_user.id, key_id)


@router.delete("/{key_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_llm_key(
    key_id: UUID,
    current_user: User = Depends(get_current_user),
    service: UserLLMKeyService = Depends(get_user_llm_key_service),
):
    service.delete(current_user.id, key_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
