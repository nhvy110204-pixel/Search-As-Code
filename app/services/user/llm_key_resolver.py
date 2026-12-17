"""Chọn khóa LLM cá nhân (BYOK) dùng cho phiên chat.

Thứ tự ưu tiên:
1. Khóa được chỉ định cho phiên (`llm_key_id`) nếu còn active và thuộc về người dùng.
2. Khóa OpenAI legacy lưu trong `users.encrypted_custom_api_keys` (nếu có).
3. Nếu `llm_key_id` là `None` (chế độ Free/mặc định) và không có khóa legacy, dùng khóa hệ thống.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from uuid import UUID

from app.core.encryption import decrypt_api_keys
from app.core.logger import service_boundary

logger = logging.getLogger(__name__)


@dataclass
class ResolvedLLMConfig:
    """Kết quả phân giải khóa: cấu hình LLM chính và map khóa theo provider."""

    personal_config: dict | None = None
    api_keys: dict[str, str] = field(default_factory=dict)

    @property
    def uses_user_key(self) -> bool:
        return bool(self.personal_config and self.personal_config.get("api_key"))

    @property
    def provider(self) -> str | None:
        if not self.personal_config:
            return None
        return self.personal_config.get("provider")


@service_boundary("Resolve User LLM Config")
def resolve_user_llm_config(uow, user_id: UUID, key_id: UUID | None = None) -> ResolvedLLMConfig:
    user = uow.users.get(user_id)
    api_keys = dict(decrypt_api_keys(user.encrypted_custom_api_keys) or {}) if user else {}

    selected: tuple[object, str] | None = None
    if key_id is not None:
        target_id = str(key_id)
        for item in uow.user_llm_keys.list_for_user(user_id):
            if not item.is_active or str(item.id) != target_id:
                continue
            raw = decrypt_api_keys(item.encrypted_api_key).get("api_key")
            if raw:
                selected = (item, raw)
                api_keys.setdefault(item.provider, raw)
            break

    personal_config = None
    if selected is not None:
        item, raw = selected
        personal_config = {
            "provider": item.provider,
            "api_key": raw,
            "base_url": item.base_url,
            "model": item.default_model,
            "key_id": str(item.id),
            "label": item.label,
        }
    elif api_keys.get("openai"):
        personal_config = {
            "provider": "openai",
            "api_key": api_keys["openai"],
            "base_url": None,
            "model": None,
            "key_id": None,
            "label": "Khóa OpenAI (legacy)",
        }

    return ResolvedLLMConfig(personal_config=personal_config, api_keys=api_keys)
