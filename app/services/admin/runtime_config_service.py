from __future__ import annotations

import json
import logging
import time
from datetime import datetime
from typing import Any, Optional
from uuid import UUID

from app.config.settings import settings
from app.core.audit import log_audit_event
from app.core.database import SessionLocal
from app.core.logger import service_boundary
from app.core.unit_of_work import UnitOfWork
from app.schemas.dto.runtime_config import RuntimeConfigResponse, RuntimeConfigUpdate
from app.services.core.redis_service import redis_cache_service

logger = logging.getLogger(__name__)

_REDIS_CACHE_KEY = "system:runtime_config:v1"
_REDIS_CACHE_TTL_SECONDS = 60
_LOCAL_CACHE_TTL_SECONDS = 5.0

# Mapping: ENV key -> (DTO field, expected type)
RUNTIME_FLAG_KEYS: dict[str, tuple[str, str]] = {
    "AGENT_TOOLS_ENABLED": ("agent_tools_enabled", "bool"),
    "AGENT_FACET_PIPELINE_ENABLED": ("agent_facet_pipeline_enabled", "bool"),
    "AGENT_FAST_PATH_ENABLED": ("agent_fast_path_enabled", "bool"),
    "AGENT_CAPABILITY_ROUTING_ENABLED": ("agent_capability_routing_enabled", "bool"),
    "SANDBOX_APPROVAL_ENABLED": ("sandbox_approval_enabled", "bool"),
    "CITATION_MODE_DEFAULT": ("citation_mode_default", "citation_mode"),
    "HISTORY_FOLLOWUP_ENABLED": ("history_followup_enabled", "bool"),
    "HISTORY_FOLLOWUP_REWRITE_ENABLED": ("history_followup_rewrite_enabled", "bool"),
    "HISTORY_FOLLOWUP_META_ENABLED": ("history_followup_meta_enabled", "bool"),
    "HISTORY_COMPACTION_LLM_ENABLED": ("history_compaction_llm_enabled", "bool"),
}

_local_cache_values: dict[str, Any] | None = None
_local_cache_expires_at: float = 0.0


def _env_defaults() -> dict[str, Any]:
    citation_default = str(
        getattr(settings, "CITATION_MODE_DEFAULT", "verified") or "verified"
    ).strip().lower()
    if citation_default not in {"off", "verified"}:
        citation_default = "off"
    return {
        "AGENT_TOOLS_ENABLED": bool(getattr(settings, "AGENT_TOOLS_ENABLED", True)),
        "AGENT_FACET_PIPELINE_ENABLED": bool(getattr(settings, "AGENT_FACET_PIPELINE_ENABLED", False)),
        "AGENT_FAST_PATH_ENABLED": bool(getattr(settings, "AGENT_FAST_PATH_ENABLED", False)),
        "AGENT_CAPABILITY_ROUTING_ENABLED": bool(
            getattr(settings, "AGENT_CAPABILITY_ROUTING_ENABLED", False)
        ),
        "SANDBOX_APPROVAL_ENABLED": bool(getattr(settings, "SANDBOX_APPROVAL_ENABLED", False)),
        "CITATION_MODE_DEFAULT": citation_default,
        "HISTORY_FOLLOWUP_ENABLED": bool(getattr(settings, "HISTORY_FOLLOWUP_ENABLED", True)),
        "HISTORY_FOLLOWUP_REWRITE_ENABLED": bool(
            getattr(settings, "HISTORY_FOLLOWUP_REWRITE_ENABLED", True)
        ),
        "HISTORY_FOLLOWUP_META_ENABLED": bool(
            getattr(settings, "HISTORY_FOLLOWUP_META_ENABLED", True)
        ),
        "HISTORY_COMPACTION_LLM_ENABLED": bool(
            getattr(settings, "HISTORY_COMPACTION_LLM_ENABLED", True)
        ),
    }


def _coerce_flag_value(key: str, raw: Any) -> Any:
    _, kind = RUNTIME_FLAG_KEYS[key]
    if kind == "bool":
        return bool(raw)
    if kind == "citation_mode":
        normalized = str(raw or "").strip().lower()
        return normalized if normalized in {"off", "verified"} else "off"
    return raw


def invalidate_runtime_config_cache() -> None:
    """Xóa cache in-process và Redis để các worker nạp lại cấu hình mới nhất."""
    global _local_cache_values, _local_cache_expires_at
    _local_cache_values = None
    _local_cache_expires_at = 0.0
    try:
        r = redis_cache_service.redis
        if r is not None:
            r.delete(_REDIS_CACHE_KEY)
    except Exception as exc:
        logger.warning("Failed to invalidate runtime config Redis cache: %s", exc)


def _set_caches(db_overrides: dict[str, Any]) -> None:
    global _local_cache_values, _local_cache_expires_at
    _local_cache_values = dict(db_overrides)
    _local_cache_expires_at = time.monotonic() + _LOCAL_CACHE_TTL_SECONDS
    try:
        r = redis_cache_service.redis
        if r is not None:
            r.setex(_REDIS_CACHE_KEY, _REDIS_CACHE_TTL_SECONDS, json.dumps(db_overrides))
    except Exception as exc:
        logger.debug("Unable to cache runtime config in Redis: %s", exc)


def get_runtime_snapshot() -> dict[str, Any]:
    """Đọc snapshot runtime flags: .env defaults + DB overrides (cache in-process -> Redis -> DB)."""
    global _local_cache_values, _local_cache_expires_at
    defaults = _env_defaults()
    now = time.monotonic()
    if _local_cache_values is not None and now < _local_cache_expires_at:
        return {**defaults, **_local_cache_values}

    try:
        r = redis_cache_service.redis
        if r is not None:
            cached = r.get(_REDIS_CACHE_KEY)
            if cached:
                parsed = json.loads(cached)
                if isinstance(parsed, dict):
                    overrides = {
                        key: _coerce_flag_value(key, parsed[key])
                        for key in parsed
                        if key in RUNTIME_FLAG_KEYS
                    }
                    _local_cache_values = dict(overrides)
                    _local_cache_expires_at = now + _LOCAL_CACHE_TTL_SECONDS
                    return {**defaults, **overrides}
    except Exception as exc:
        logger.debug("Redis read failed for runtime config: %s", exc)

    db = None
    try:
        db = SessionLocal()
        with UnitOfWork(db, read_only=True) as uow:
            rows = uow.system_configs.list_by_keys(list(RUNTIME_FLAG_KEYS.keys()))
            overrides = {
                row.key: _coerce_flag_value(row.key, row.value)
                for row in rows
                if row.key in RUNTIME_FLAG_KEYS
            }
            _set_caches(overrides)
            return {**defaults, **overrides}
    except Exception as exc:
        logger.debug("DB read failed for runtime config, using .env defaults: %s", exc)
        _local_cache_values = {}
        _local_cache_expires_at = now + _LOCAL_CACHE_TTL_SECONDS
        return defaults
    finally:
        if db is not None:
            db.close()


def get_runtime_bool(key: str, default: bool = False) -> bool:
    snapshot = get_runtime_snapshot()
    if key in snapshot:
        return bool(snapshot[key])
    return bool(getattr(settings, key, default))


def get_runtime_str(key: str, default: str = "") -> str:
    snapshot = get_runtime_snapshot()
    if key in snapshot:
        return str(snapshot[key])
    return str(getattr(settings, key, default) or default)


class RuntimeConfigService:
    """Quản lý runtime feature flags cho trang Admin (DB làm nguồn chính + Redis cache)."""

    def __init__(self, uow: UnitOfWork):
        self.uow = uow

    def _build_response(self) -> tuple[RuntimeConfigResponse, dict[str, Any]]:
        defaults = _env_defaults()
        rows = self.uow.system_configs.list_by_keys(list(RUNTIME_FLAG_KEYS.keys()))
        by_key = {row.key: row for row in rows}

        effective: dict[str, Any] = {}
        overrides: dict[str, Any] = {}
        sources: dict[str, str] = {}
        latest_updated_at: Optional[datetime] = None

        for key in RUNTIME_FLAG_KEYS:
            row = by_key.get(key)
            if row is not None:
                val = _coerce_flag_value(key, row.value)
                effective[key] = val
                overrides[key] = val
                sources[key] = "db"
                if row.updated_at and (latest_updated_at is None or row.updated_at > latest_updated_at):
                    latest_updated_at = row.updated_at
            else:
                effective[key] = defaults[key]
                sources[key] = "env"

        dto = RuntimeConfigResponse(
            agent_tools_enabled=effective["AGENT_TOOLS_ENABLED"],
            agent_facet_pipeline_enabled=effective["AGENT_FACET_PIPELINE_ENABLED"],
            agent_fast_path_enabled=effective["AGENT_FAST_PATH_ENABLED"],
            agent_capability_routing_enabled=effective["AGENT_CAPABILITY_ROUTING_ENABLED"],
            sandbox_approval_enabled=effective["SANDBOX_APPROVAL_ENABLED"],
            citation_mode_default=effective["CITATION_MODE_DEFAULT"],
            history_followup_enabled=effective["HISTORY_FOLLOWUP_ENABLED"],
            history_followup_rewrite_enabled=effective["HISTORY_FOLLOWUP_REWRITE_ENABLED"],
            history_followup_meta_enabled=effective["HISTORY_FOLLOWUP_META_ENABLED"],
            history_compaction_llm_enabled=effective["HISTORY_COMPACTION_LLM_ENABLED"],
            sources=sources,
            updated_at=latest_updated_at,
        )
        return dto, overrides

    @service_boundary("Get Runtime Config")
    def get_effective_config(self) -> RuntimeConfigResponse:
        dto, overrides = self._build_response()
        _set_caches(overrides)
        return dto

    @service_boundary("Update Runtime Config")
    def update_config(
        self,
        payload: RuntimeConfigUpdate,
        *,
        actor_user_id: Optional[UUID] = None,
        ip_address: Optional[str] = None,
        user_agent: Optional[str] = None,
    ) -> RuntimeConfigResponse:
        changes: dict[str, Any] = {}
        for env_key, (dto_field, _) in RUNTIME_FLAG_KEYS.items():
            val = getattr(payload, dto_field, None)
            if val is not None:
                coerced = _coerce_flag_value(env_key, val)
                self.uow.system_configs.upsert_key(
                    env_key,
                    coerced,
                    updated_by=actor_user_id,
                )
                changes[env_key] = coerced

        reset_keys = [k for k in (payload.reset_keys or []) if k in RUNTIME_FLAG_KEYS]
        if reset_keys:
            self.uow.system_configs.delete_keys(reset_keys)

        log_audit_event(
            self.uow,
            user_id=actor_user_id,
            action="runtime_config.update",
            status="success",
            context={"changes": changes, "reset_keys": reset_keys},
            ip_address=ip_address,
            user_agent=user_agent,
        )

        dto, overrides = self._build_response()
        invalidate_runtime_config_cache()
        _set_caches(overrides)
        return dto
