from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.dependencies.auth import get_current_user
from app.core.database import get_db
from app.core.unit_of_work import UnitOfWork
from app.models.user import User
from app.schemas.dto.usage import UsageResponse
from app.services.user.usage_service import UsageService

router = APIRouter(prefix="/usage", tags=["Usage"])


def get_usage_service(db: Session = Depends(get_db)):
    with UnitOfWork(db, read_only=True) as uow:
        yield UsageService(uow)


@router.get("/", response_model=UsageResponse)
def get_usage(
    current_user: User = Depends(get_current_user),
    service: UsageService = Depends(get_usage_service),
):
    """Mức sử dụng hiện tại của tài khoản so với hạn mức gói miễn phí."""
    return service.get_usage(current_user.id)
