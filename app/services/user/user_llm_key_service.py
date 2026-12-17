import logging
import hashlib
import ipaddress
import socket
from datetime import datetime, timezone
from uuid import UUID
from urllib.parse import urlsplit

from fastapi import HTTPException

from app.core.audit import log_audit_event
from app.core.encryption import decrypt_api_keys, encrypt_api_keys
from app.core.logger import service_boundary
from app.config.settings import settings
from app.models.user_llm_key import UserLLMKey
from app.repositories.user_llm_key import UserLLMKeyRepository
from app.schemas.dto.llm_discovery import LlmModelDiscoveryRequest
from app.schemas.dto.user_llm_key import UserLLMKeyCreate, UserLLMKeyUpdate
from app.services.llm.model_discovery_service import ModelDiscoveryService

logger = logging.getLogger(__name__)


def _sanitize_discovered_models(models: list[str] | None) -> list[str]:
    """Dedupe/strip client-reported model ids and cap the stored list."""
    seen: list[str] = []
    for value in models or []:
        cleaned = str(value or "").strip()[:200]
        if cleaned and cleaned not in seen:
            seen.append(cleaned)
        if len(seen) >= 1000:
            break
    return seen


class UserLLMKeyService:
    def __init__(self, repository: UserLLMKeyRepository, uow):
        self.repository = repository
        self.uow = uow

    @service_boundary("List User LLM Keys")
    def list_for_user(self, user_id: UUID) -> list[UserLLMKey]:
        items = self.repository.list_for_user(user_id)
        self._share_discovered_models(items)
        return items

    # -- discovered-models sharing (per provider + credential) ---------------

    @staticmethod
    def _plain_key(encrypted: str) -> str | None:
        try:
            return decrypt_api_keys(encrypted).get("api_key") or None
        except Exception:
            return None

    def _credential_groups(self, items: list[UserLLMKey]) -> dict[tuple[str, str], list[UserLLMKey]]:
        """Group key rows by (provider, credential fingerprint).

        Several rows can share one credential (one per default model from
        the multi-select add form); the discovered model list belongs to
        the credential, not to an individual row.
        """
        groups: dict[tuple[str, str], list[UserLLMKey]] = {}
        for item in items:
            plain = self._plain_key(item.encrypted_api_key)
            if not plain:
                continue
            fingerprint = hashlib.sha256(plain.encode()).hexdigest()
            groups.setdefault((item.provider, fingerprint), []).append(item)
        return groups

    def _share_discovered_models(self, items: list[UserLLMKey]) -> None:
        """Fill empty rows from the richest sibling sharing their credential."""
        for group in self._credential_groups(items).values():
            sources = [i for i in group if getattr(i, "discovered_models", None)]
            if not sources:
                continue
            best = max(
                sources,
                key=lambda i: (
                    i.discovered_at or datetime.min.replace(tzinfo=timezone.utc),
                    len(i.discovered_models),
                ),
            )
            for item in group:
                if not getattr(item, "discovered_models", None):
                    item.discovered_models = list(best.discovered_models)
                    item.discovered_at = best.discovered_at

    def _propagate_discovered(
        self, user_id: UUID, provider: str, plain_key: str, models: list[str], discovered_at
    ) -> None:
        """Persist a fresh list onto every sibling row sharing the credential."""
        if not models:
            return
        for item in self.repository.list_for_user(user_id):
            if item.provider != provider:
                continue
            if self._plain_key(item.encrypted_api_key) != plain_key:
                continue
            if list(getattr(item, "discovered_models", []) or []) == models:
                continue
            self.repository.update(
                item,
                {"discovered_models": list(models), "discovered_at": discovered_at},
            )

    @service_boundary("Create User LLM Key")
    def create(self, user_id: UUID, payload: UserLLMKeyCreate) -> UserLLMKey:
        provider = payload.provider.lower()
        supported_providers = {"openai", "anthropic", "google", "deepseek", "nvidia"}
        if provider not in supported_providers:
            raise HTTPException(status_code=400, detail="Unsupported LLM provider")
        if provider in {"anthropic", "google", "deepseek", "nvidia"} and not payload.default_model:
            raise HTTPException(status_code=400, detail="Select a model for this provider")
        if provider in {"anthropic", "google"} and payload.base_url:
            raise HTTPException(status_code=400, detail="Custom base URLs require OpenAI-compatible provider")
        self._validate_base_url(payload.base_url)
        hint = self._hint(payload.api_key)
        discovered = _sanitize_discovered_models(payload.discovered_models)
        item = self.repository.create({
            "user_id": user_id,
            "provider": provider,
            "label": payload.label,
            "base_url": payload.base_url,
            "default_model": payload.default_model,
            "encrypted_api_key": encrypt_api_keys({"api_key": payload.api_key}),
            "key_hint": hint,
            "is_active": True,
            "discovered_models": discovered,
            "discovered_at": datetime.now(timezone.utc) if discovered else None,
        })
        if discovered:
            self._propagate_discovered(user_id, provider, payload.api_key, discovered, item.discovered_at)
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
        old_plain = self._plain_key(item.encrypted_api_key)
        if payload.api_key:
            changes["encrypted_api_key"] = encrypt_api_keys({"api_key": payload.api_key})
            changes["key_hint"] = self._hint(payload.api_key)
        if payload.discovered_models is not None:
            discovered = _sanitize_discovered_models(payload.discovered_models)
            changes["discovered_models"] = discovered
            changes["discovered_at"] = datetime.now(timezone.utc) if discovered else None
        elif payload.api_key:
            # A rotated credential must not inherit the old key's model list.
            changes["discovered_models"] = []
            changes["discovered_at"] = None
        updated = self.repository.update(item, changes)
        if payload.discovered_models is not None and changes.get("discovered_models"):
            self._propagate_discovered(
                user_id,
                item.provider,
                payload.api_key or old_plain or "",
                changes["discovered_models"],
                changes["discovered_at"],
            )
        log_audit_event(
            uow=self.uow, user_id=user_id, project_id=None, action="llm_key.update", status="success",
            context={"provider": updated.provider, "key_hint": updated.key_hint},
        )
        return updated

    @service_boundary("Refresh Discovered LLM Models")
    async def refresh_discovered_models(self, user_id: UUID, key_id: UUID) -> UserLLMKey:
        """Re-probe the provider with the stored credential and persist the list."""
        item = self._owned(user_id, key_id)
        api_key = decrypt_api_keys(item.encrypted_api_key).get("api_key")
        if not api_key:
            raise HTTPException(status_code=400, detail="Không đọc được khóa đã lưu cho khóa này.")
        result = await ModelDiscoveryService().list_models(
            LlmModelDiscoveryRequest(
                provider=item.provider,
                api_key=api_key,
                base_url=item.base_url,
            )
        )
        discovered = _sanitize_discovered_models(result.models)
        discovered_at = datetime.now(timezone.utc)
        updated = self.repository.update(
            item,
            {
                "discovered_models": discovered,
                "discovered_at": discovered_at,
            },
        )
        self._propagate_discovered(user_id, item.provider, api_key, discovered, discovered_at)
        log_audit_event(
            uow=self.uow, user_id=user_id, project_id=None, action="llm_key.discover", status="success",
            context={"provider": updated.provider, "key_hint": updated.key_hint, "model_count": len(result.models)},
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
        if parsed.scheme != "https":
            raise HTTPException(status_code=400, detail="Provider base URL must use HTTPS in production")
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
