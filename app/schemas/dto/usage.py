from datetime import datetime

from pydantic import BaseModel, Field


class UsageResponse(BaseModel):
    """Mức sử dụng hiện tại của người dùng so với hạn mức gói tài khoản."""

    plan_id: str
    plan_label: str
    used_percent: int = Field(..., ge=0)
    resets_at: datetime

    storage_bytes: int
    storage_limit_bytes: int

    daily_messages: int
    daily_messages_limit: int

    daily_platform_tokens: int
    daily_platform_tokens_limit: int

    daily_platform_cost_usd: float
    daily_platform_cost_usd_limit: float

    projects: int
    projects_limit: int | None = None

    documents: int
    documents_limit: int | None = None

    byok_enabled: bool
    byok_key_count: int
    byok_providers: list[str] = []
    uses_user_key: bool
    effective_provider: str | None = None
    effective_key_id: str | None = None
    effective_key_label: str | None = None
    effective_model: str | None = None
