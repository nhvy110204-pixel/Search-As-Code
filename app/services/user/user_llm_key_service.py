import logging
import ipaddress
import socket
from uuid import UUID
from urllib.parse import urlsplit

from fastapi import HTTPException

from app.core.audit import log_audit_event
from app.core.encryption import decrypt_api_keys, encrypt_api_keys
from app.core.logger import service_boundary
from app.config.settings import settings
from app.models.user_llm_key import UserLLMKey
from app.repositories.user_llm_key import UserLLMKeyRepository
from app.schemas.dto.user_llm_key import UserLLMKeyCreate, UserLLMKeyUpdate

logger = logging.getLogger(__name__)


class UserLLMKeyService:
    def __init__(self, repository: UserLLMKeyRepository, uow):
        self.repository = repository
        self.uow = uow

    @service_boundary("List User LLM Keys")
    def list_for_user(self, user_id: UUID) -> list[UserLLMKey]:
        return self.repository.list_for_user(user_id)

    @service_boundary("Create User LLM Key")
    def create(self, user_id: UUID, payload: UserLLMKeyCreate) -> UserLLMKey:
        provider = payload.provider.lower()
        supported_providers = {"openai", "openai_compat", "anthropic", "google"}
        if provider not in supported_providers:
            raise HTTPException(status_code=400, detail="Unsupported LLM provider")
        if provider in {"anthropic", "google"} and not payload.default_model:
            raise HTTPException(status_code=400, detail="Select a model for this provider")
        if provider in {"anthropic", "google"} and payload.base_url:
            raise HTTPException(status_code=400, detail="Custom base URLs require OpenAI-compatible provider")
        self._validate_base_url(payload.base_url)
        hint = self._hint(payload.api_key)
        if payload.is_default:
            self.repository.unset_other_defaults(user_id, provider)
        item = self.repository.create({
            "user_id": user_id,
            "provider": provider,
            "label": payload.label,
            "base_url": payload.base_url,
            "default_model": payload.default_model,
            "encrypted_api_key": encrypt_api_keys({"api_key": payload.api_key}),
            "key_hint": hint,
            "is_default": payload.is_default,
            "is_active": True,
        })
        log_audit_event(
            uow=self.uow, user_id=user_id, project_id=None, action="llm_key.create", status="success",
            context={"provider": item.provider, "key_hint": item.key_hint},
        )
        return item

    @service_boundary("Update User LLM Key")
    def update(self, user_id: UUID, key_id: UUID, payload: UserLLMKeyUpdate) -> UserLLMKey:
        item = self._owned(user_id, key_id)
        changes = payload.model_dump(exclude_unset=True, exclude={"api_key"})
        if "base_url" in changes:
            self._validate_base_url(changes["base_url"])
        if payload.api_key:
            changes["encrypted_api_key"] = encrypt_api_keys({"api_key": payload.api_key})
            changes["key_hint"] = self._hint(payload.api_key)
        if changes.get("is_default") is True:
            self.repository.unset_other_defaults(user_id, item.provider, except_id=item.id)
        updated = self.repository.update(item, changes)
        log_audit_event(
            uow=self.uow, user_id=user_id, project_id=None, action="llm_key.update", status="success",
            context={"provider": updated.provider, "key_hint": updated.key_hint},
        )
        return updated

    @service_boundary("Delete User LLM Key")
    def delete(self, user_id: UUID, key_id: UUID) -> None:
        item = self._owned(user_id, key_id)
        provider, hint = item.provider, item.key_hint
        self.repository.hard_delete(item.id)
        log_audit_event(
            uow=self.uow, user_id=user_id, project_id=None, action="llm_key.delete", status="success",
            context={"provider": provider, "key_hint": hint},
        )

    @service_boundary("Resolve Effective User LLM Config")
    def resolve_effective_llm_config(
        self, user_id: UUID, requested_provider: str | None = None, requested_model: str | None = None
    ) -> dict | None:
        candidates = self.repository.list_for_user(user_id)
        provider = requested_provider.lower() if requested_provider else None
        candidates = [item for item in candidates if item.is_active and (provider is None or item.provider == provider)]
        item = next((key for key in candidates if key.is_default), candidates[0] if candidates else None)
        if item is None:
            return None
        decrypted = decrypt_api_keys(item.encrypted_api_key)
        key = decrypted.get("api_key")
        if not key:
            logger.error("Unable to resolve encrypted LLM key user_id=%s provider=%s", user_id, item.provider)
            return None
        return {
            "provider": item.provider,
            "api_key": key,
            "base_url": item.base_url,
            "model": requested_model or item.default_model,
            "key_id": str(item.id),
        }

    def _owned(self, user_id: UUID, key_id: UUID) -> UserLLMKey:
        item = self.repository.get(key_id)
        if item is None or item.user_id != user_id:
            raise HTTPException(status_code=404, detail="LLM key not found")
        return item

    @staticmethod
    def _hint(raw_key: str) -> str:
        return f"…{raw_key[-4:]}"

    @staticmethod
    def _validate_base_url(base_url: str | None) -> None:
        if not base_url:
            return
        parsed = urlsplit(base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
            raise HTTPException(status_code=400, detail="Invalid provider base URL")
        if parsed.query or parsed.fragment:
            raise HTTPException(status_code=400, detail="Provider base URL cannot include query or fragment")
        if settings.APP_ENV != "prod":
            return
        try:
            addresses = {
                item[4][0]
                for item in socket.getaddrinfo(
                    parsed.hostname,
                    parsed.port or (443 if parsed.scheme == "https" else 80),
                )
            }
        except OSError as exc:
            raise HTTPException(status_code=400, detail="Provider base URL could not be resolved") from exc
        if not addresses or any(not ipaddress.ip_address(address).is_global for address in addresses):
            raise HTTPException(status_code=400, detail="Private provider endpoints are disabled in production")
