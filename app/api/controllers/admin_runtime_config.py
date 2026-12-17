from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from sqlalchemy.orm import Session

from app.api.dependencies.auth import require_admin
from app.core.database import get_db
from app.core.unit_of_work import UnitOfWork
from app.models.user import User
from app.schemas.dto.runtime_config import RuntimeConfigResponse, RuntimeConfigUpdate
from app.services.admin.runtime_config_service import RuntimeConfigService

router = APIRouter(prefix="/admin/runtime-config", tags=["Admin Runtime Config"])


def get_runtime_config_service(db: Session = Depends(get_db)):
    with UnitOfWork(db, read_only=True) as uow:
        yield RuntimeConfigService(uow)


def get_runtime_config_service_write(db: Session = Depends(get_db)):
    with UnitOfWork(db) as uow:
        yield RuntimeConfigService(uow)


@router.get("", response_model=RuntimeConfigResponse)
def get_runtime_config(
    _admin: User = Depends(require_admin),
    service: RuntimeConfigService = Depends(get_runtime_config_service),
) -> RuntimeConfigResponse:
    """Lấy cấu hình runtime feature flags hiện tại (DB override + mặc định .env)."""
    return service.get_effective_config()


@router.patch("", response_model=RuntimeConfigResponse)
def update_runtime_config(
    payload: RuntimeConfigUpdate,
    request: Request,
    admin_user: User = Depends(require_admin),
    service: RuntimeConfigService = Depends(get_runtime_config_service_write),
) -> RuntimeConfigResponse:
    """Cập nhật hoặc reset về mặc định .env cho các runtime feature flags."""
    ip_address = request.client.host if request.client else None
    user_agent = request.headers.get("user-agent")
    return service.update_config(
        payload,
        actor_user_id=admin_user.id,
        ip_address=ip_address,
        user_agent=user_agent,
    )
