"""Định nghĩa các gói tài khoản và hạn mức sử dụng miễn phí.

Gói "pro" dùng chung các giá trị mặc định của hệ thống (nhóm Chat/Budget trong
`settings`) nên hành vi hiện tại của người dùng trả phí không thay đổi. Gói
"free" siết hạn mức để bảo vệ chi phí nền tảng, còn "enterprise" nới rộng.
Mọi giá trị đều có thể ghi đè bằng biến môi trường.
"""

from dataclasses import dataclass

from app.config.settings import settings
from app.shared.enums import UserPlan

GB = 1024 * 1024 * 1024


@dataclass(frozen=True)
class PlanLimits:
    """Hạn mức áp dụng cho một gói tài khoản."""

    id: str
    label: str
    storage_bytes: int
    max_projects: int
    max_documents_per_project: int
    daily_messages: int
    daily_messages_byok: int
    messages_per_minute: int
    concurrent_streams: int
    daily_platform_tokens: int
    daily_platform_cost_usd: float
    max_tokens_per_task: int
    max_cost_usd_per_task: float
    byok_allowed: bool = True

    @property
    def unlimited_projects(self) -> bool:
        return self.max_projects <= 0

    @property
    def unlimited_documents(self) -> bool:
        return self.max_documents_per_project <= 0

    @property
    def unlimited_daily_messages(self) -> bool:
        return self.daily_messages <= 0

    def message_limit(self, uses_user_key: bool) -> int:
        """Hạn mức tin nhắn/ngày: người dùng có khóa riêng được hạn mức cao hơn."""
        if uses_user_key:
            return self.daily_messages_byok
        return self.daily_messages


PLANS: dict[str, PlanLimits] = {
    UserPlan.FREE.value: PlanLimits(
        id=UserPlan.FREE.value,
        label="Gói miễn phí",
        storage_bytes=settings.PLAN_FREE_STORAGE_BYTES,
        max_projects=settings.PLAN_FREE_MAX_PROJECTS,
        max_documents_per_project=settings.PLAN_FREE_MAX_DOCUMENTS_PER_PROJECT,
        daily_messages=settings.PLAN_FREE_DAILY_MESSAGES,
        daily_messages_byok=settings.PLAN_FREE_DAILY_MESSAGES_BYOK,
        messages_per_minute=settings.PLAN_FREE_MESSAGES_PER_MINUTE,
        concurrent_streams=settings.PLAN_FREE_CONCURRENT_STREAMS,
        daily_platform_tokens=settings.PLAN_FREE_DAILY_PLATFORM_TOKENS,
        daily_platform_cost_usd=settings.PLAN_FREE_DAILY_PLATFORM_COST_USD,
        max_tokens_per_task=settings.PLAN_FREE_MAX_TOKENS_PER_TASK,
        max_cost_usd_per_task=settings.PLAN_FREE_MAX_COST_USD_PER_TASK,
    ),
    UserPlan.PRO.value: PlanLimits(
        id=UserPlan.PRO.value,
        label="Gói Pro",
        storage_bytes=settings.USER_QUOTA_DEFAULT_BYTES,
        max_projects=settings.PLAN_FREE_MAX_PROJECTS * 10,
        max_documents_per_project=settings.PLAN_FREE_MAX_DOCUMENTS_PER_PROJECT * 10,
        daily_messages=settings.CHAT_STREAM_DAILY_LIMIT,
        daily_messages_byok=settings.CHAT_STREAM_DAILY_LIMIT * 3,
        messages_per_minute=settings.CHAT_STREAM_RATE_LIMIT_PER_MINUTE,
        concurrent_streams=settings.CHAT_STREAM_CONCURRENT_LIMIT,
        daily_platform_tokens=settings.MAX_PLATFORM_TOKENS_PER_USER_DAILY,
        daily_platform_cost_usd=settings.MAX_PLATFORM_COST_USD_PER_USER_DAILY,
        max_tokens_per_task=settings.MAX_TOKENS_PER_TASK,
        max_cost_usd_per_task=settings.MAX_COST_USD_PER_TASK,
    ),
    UserPlan.ENTERPRISE.value: PlanLimits(
        id=UserPlan.ENTERPRISE.value,
        label="Gói Doanh nghiệp",
        storage_bytes=settings.PLAN_ENTERPRISE_STORAGE_BYTES,
        max_projects=settings.PLAN_ENTERPRISE_MAX_PROJECTS,
        max_documents_per_project=settings.PLAN_ENTERPRISE_MAX_DOCUMENTS_PER_PROJECT,
        daily_messages=settings.PLAN_ENTERPRISE_DAILY_MESSAGES,
        daily_messages_byok=settings.PLAN_ENTERPRISE_DAILY_MESSAGES_BYOK,
        messages_per_minute=settings.PLAN_ENTERPRISE_MESSAGES_PER_MINUTE,
        concurrent_streams=settings.PLAN_ENTERPRISE_CONCURRENT_STREAMS,
        daily_platform_tokens=settings.PLAN_ENTERPRISE_DAILY_PLATFORM_TOKENS,
        daily_platform_cost_usd=settings.PLAN_ENTERPRISE_DAILY_PLATFORM_COST_USD,
        max_tokens_per_task=settings.PLAN_ENTERPRISE_MAX_TOKENS_PER_TASK,
        max_cost_usd_per_task=settings.PLAN_ENTERPRISE_MAX_COST_USD_PER_TASK,
    ),
}

DEFAULT_PLAN_ID = UserPlan.FREE.value


def get_plan(plan_id: str | None) -> PlanLimits:
    """Trả về hạn mức của gói tài khoản; gói không hợp lệ rơi về gói miễn phí."""
    if not plan_id:
        return PLANS[DEFAULT_PLAN_ID]
    return PLANS.get(str(plan_id).lower(), PLANS[DEFAULT_PLAN_ID])
