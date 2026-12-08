"""Kiểm tra hạn mức theo gói tài khoản trước khi nạp tài liệu."""

from uuid import UUID

from fastapi import HTTPException

from app.config.plans import get_plan
from app.core.logger import service_boundary
from app.core.unit_of_work import UnitOfWork


@service_boundary("Get User Plan")
def get_user_plan(uow: UnitOfWork, user_id: UUID):
    """Gói tài khoản của người dùng; thiếu user thì dùng gói mặc định."""
    user = uow.users.get(user_id)
    return get_plan(user.plan if user else None)


@service_boundary("Check Upload Quota")
def check_upload_quota(
    uow_factory: UnitOfWork,
    user_id: UUID,
    project_id: UUID,
    file_size: int,
) -> None:
    """Chặn vượt dung lượng lưu trữ hoặc số tài liệu tối đa của gói.

    Hai kiểm tra dùng chung một transaction để số liệu đọc được nhất quán.
    """
    with uow_factory() as uow:
        plan = get_user_plan(uow, user_id)

        current_usage = uow.documents.get_user_storage_usage(user_id)
        if current_usage + file_size > plan.storage_bytes:
            quota_limit_gb = plan.storage_bytes / (1024 * 1024 * 1024)
            current_usage_gb = current_usage / (1024 * 1024 * 1024)
            raise HTTPException(
                status_code=429,
                detail=(
                    f"Storage quota exceeded. Current usage: {current_usage_gb:.2f}GB, "
                    f"Limit: {quota_limit_gb:.2f}GB"
                ),
            )

        if plan.unlimited_documents:
            return

        current_documents = uow.documents.count_project_documents(project_id)
        if current_documents >= plan.max_documents_per_project:
            raise HTTPException(
                status_code=429,
                detail=(
                    f"Document quota exceeded. This project already has {current_documents} "
                    f"documents, limit: {plan.max_documents_per_project}"
                ),
            )
