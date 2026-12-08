"""Tổng hợp mức sử dụng của người dùng để hiển thị trên giao diện (gói miễn phí)."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from uuid import UUID

from app.config.plans import get_plan
from app.core.logger import service_boundary
from app.core.unit_of_work import UnitOfWork
from app.schemas.dto.usage import UsageResponse
from app.services.agent.budget_service import get_platform_daily_usage
from app.services.user.llm_key_resolver import resolve_user_llm_config

logger = logging.getLogger(__name__)


class UsageService:
    def __init__(self, uow: UnitOfWork):
        self.uow = uow

    @service_boundary("Get User Usage")
    def get_usage(self, user_id: UUID) -> UsageResponse:
        user = self.uow.users.get(user_id)
        plan = get_plan(user.plan if user else None)

        storage_bytes = self.uow.documents.get_user_storage_usage(user_id)
        documents = self.uow.documents.count_user_documents(user_id)
        projects = self.uow.projects.count_owned_projects(user_id)

        day_start = datetime.now(timezone.utc) - timedelta(days=1)
        daily_messages = self.uow.chat_stream_runs.count_user_runs(user_id, created_after=day_start)
        daily_tokens, daily_cost = get_platform_daily_usage(user_id)

        keys = self.uow.user_llm_keys.list_for_user(user_id)
        active_keys = [item for item in keys if item.is_active]
        resolved = resolve_user_llm_config(self.uow, user_id)
        personal = resolved.personal_config

        message_limit = plan.message_limit(bool(active_keys))
        # Hạn mức tài liệu được áp theo từng dự án; đổi sang tổng số tài liệu tối đa của gói
        # để "đã dùng / hạn mức" so sánh được với nhau.
        documents_limit = (
            None
            if plan.unlimited_documents or plan.unlimited_projects
            else plan.max_documents_per_project * plan.max_projects
        )

        ratios = [
            storage_bytes / plan.storage_bytes if plan.storage_bytes else 0.0,
            daily_messages / message_limit if message_limit else 0.0,
            daily_tokens / plan.daily_platform_tokens if plan.daily_platform_tokens else 0.0,
            daily_cost / plan.daily_platform_cost_usd if plan.daily_platform_cost_usd else 0.0,
        ]
        used_percent = int(min(100.0, max(ratios) * 100))

        resets_at = (datetime.now(timezone.utc) + timedelta(days=1)).replace(
            hour=0, minute=0, second=0, microsecond=0
        )

        return UsageResponse(
            plan_id=plan.id,
            plan_label=plan.label,
            used_percent=used_percent,
            resets_at=resets_at,
            storage_bytes=storage_bytes,
            storage_limit_bytes=plan.storage_bytes,
            daily_messages=daily_messages,
            daily_messages_limit=message_limit,
            daily_platform_tokens=daily_tokens,
            daily_platform_tokens_limit=plan.daily_platform_tokens,
            daily_platform_cost_usd=round(daily_cost, 4),
            daily_platform_cost_usd_limit=plan.daily_platform_cost_usd,
            projects=projects,
            projects_limit=None if plan.unlimited_projects else plan.max_projects,
            documents=documents,
            documents_limit=documents_limit,
            byok_enabled=plan.byok_allowed,
            byok_key_count=len(active_keys),
            byok_providers=sorted({item.provider for item in active_keys}),
            uses_user_key=bool(personal and personal.get("api_key")),
            effective_provider=personal.get("provider") if personal else None,
            effective_key_id=personal.get("key_id") if personal else None,
            effective_key_label=personal.get("label") if personal else None,
            effective_model=personal.get("model") if personal else None,
        )
