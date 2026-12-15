from fastapi import APIRouter, Depends, HTTPException, status, Request
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from uuid import UUID

from app.api.dependencies.auth import get_current_user
from app.models.user import User
from app.core.database import get_db
from app.core.unit_of_work import UnitOfWork
from app.services.user.user_service import UserService
from app.schemas.dto.user import (
    UserCreate,
    UserPreferencesResponse,
    UserPreferencesUpdate,
    UserResponse,
    UserListResponse,
    UserUpdate,
)
from app.services.user.preferences_service import (
    InvalidPreferencesError,
    UserPreferencesService,
    validate_preferences_update,
)
from app.api.controllers.auth import _enforce_registration_rate_limit

router = APIRouter(prefix="/users", tags=["users"])


def get_user_service(db: Session = Depends(get_db)):
    """Dependency that yields a `UserService` within a UnitOfWork transaction."""
    with UnitOfWork(db) as uow:
        yield UserService(repository=uow.users, uow=uow)


def get_user_service_readonly(db: Session = Depends(get_db)):
    """Dependency that yields a `UserService` within a read-only UnitOfWork."""
    with UnitOfWork(db, read_only=True) as uow:
        yield UserService(repository=uow.users, uow=uow)


def get_preferences_service(db: Session = Depends(get_db)):
    """Dependency that yields a slice-H `UserPreferencesService` (writable)."""
    with UnitOfWork(db) as uow:
        yield UserPreferencesService(repository=uow.users, uow=uow)


def get_preferences_service_readonly(db: Session = Depends(get_db)):
    """Dependency that yields a slice-H `UserPreferencesService` (read-only)."""
    with UnitOfWork(db, read_only=True) as uow:
        yield UserPreferencesService(repository=uow.users, uow=uow)


@router.post("/", response_model=UserResponse, status_code=status.HTTP_201_CREATED)
def create_user(payload: UserCreate, request: Request, service: UserService = Depends(get_user_service)):
    _enforce_registration_rate_limit(request)
    try:
        client_ip = request.client.host if request.client else None
        user_agent = request.headers.get("user-agent")
        user = service.create(payload, ip_address=client_ip, user_agent=user_agent)
        return user
    except IntegrityError:
        raise HTTPException(status_code=400, detail="Email or username already exists")


@router.get("/me/preferences", response_model=UserPreferencesResponse)
def get_me_preferences(
    current_user: User = Depends(get_current_user),
    service: UserPreferencesService = Depends(get_preferences_service_readonly),
):
    """Slice H: catalog (tools/commands/modes) merged with this user's toggles."""
    return service.get_preferences_for_user(current_user)


@router.put("/me/preferences", response_model=UserPreferencesResponse)
def update_me_preferences(
    payload: UserPreferencesUpdate,
    current_user: User = Depends(get_current_user),
    service: UserPreferencesService = Depends(get_preferences_service),
):
    """Slice H: persist a partial preferences update; returns the GET shape."""
    try:
        # Validate at the HTTP edge so bad ids map to 400 (the service
        # re-validates defensively; the normalized form is idempotent).
        normalized = validate_preferences_update(
            payload.model_dump(exclude_unset=True)
        )
        return service.update_preferences(current_user.id, normalized)
    except InvalidPreferencesError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "message": "Invalid preference ids",
                "invalid_tools": exc.invalid_tools,
                "invalid_commands": exc.invalid_commands,
                **(
                    {"invalid_citation_mode": exc.invalid_citation_mode}
                    if exc.invalid_citation_mode is not None
                    else {}
                ),
            },
        ) from exc
    except LookupError as exc:
        raise HTTPException(status_code=404, detail="User not found") from exc


@router.get("/{user_id}", response_model=UserResponse)
def get_user(
    user_id: UUID,
    current_user: User = Depends(get_current_user),
    service: UserService = Depends(get_user_service_readonly),
):
    if current_user.id != user_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found")
    user = service.get(user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    return user


@router.put("/{user_id}", response_model=UserResponse)
def update_user(
    user_id: UUID,
    payload: UserUpdate,
    request: Request,
    current_user: User = Depends(get_current_user),
    service: UserService = Depends(get_user_service)
):
    if current_user.id != user_id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Cannot update another user")
    client_ip = request.client.host if request.client else None
    user_agent = request.headers.get("user-agent")
    user = service.update(user_id, payload, ip_address=client_ip, user_agent=user_agent)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    return user


@router.delete("/{user_id}")
def delete_user(
    user_id: UUID,
    request: Request,
    current_user: User = Depends(get_current_user),
    service: UserService = Depends(get_user_service)
):
    if current_user.id != user_id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Cannot delete another user")
    client_ip = request.client.host if request.client else None
    user_agent = request.headers.get("user-agent")
    ok = service.delete(user_id, actor_id=current_user.id, ip_address=client_ip, user_agent=user_agent)
    if not ok:
        raise HTTPException(status_code=404, detail="User not found or cannot be deleted")
    return {"ok": True}
