from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from fastapi import HTTPException

from app.api.dependencies.auth import require_admin
from app.config.settings import settings
from app.schemas.dto.runtime_config import RuntimeConfigUpdate
from app.services.admin.runtime_config_service import (
    RuntimeConfigService,
    get_runtime_bool,
    get_runtime_str,
    invalidate_runtime_config_cache,
)


def _mock_uow(initial_rows=None):
    rows = list(initial_rows or [])
    uow = MagicMock()
    uow.system_configs.list_by_keys.side_effect = lambda keys: [
        r for r in rows if r.key in keys
    ]

    def upsert_key(key, value, *, updated_by=None):
        now = datetime.now(timezone.utc)
        for r in rows:
            if r.key == key:
                r.value = value
                r.updated_by = updated_by
                r.updated_at = now
                return r
        row = SimpleNamespace(
            id=uuid4(),
            key=key,
            value=value,
            updated_by=updated_by,
            created_at=now,
            updated_at=now,
        )
        rows.append(row)
        return row

    def delete_keys(keys):
        before = len(rows)
        rows[:] = [r for r in rows if r.key not in keys]
        return before - len(rows)

    uow.system_configs.upsert_key.side_effect = upsert_key
    uow.system_configs.delete_keys.side_effect = delete_keys
    return uow


def test_runtime_config_service_defaults_and_partial_update(monkeypatch):
    invalidate_runtime_config_cache()
    monkeypatch.setattr(settings, "AGENT_FAST_PATH_ENABLED", False)
    monkeypatch.setattr(settings, "CITATION_MODE_DEFAULT", "off")
    monkeypatch.setattr("app.services.admin.runtime_config_service.log_audit_event", MagicMock())
    monkeypatch.setattr("app.services.admin.runtime_config_service.redis_cache_service", SimpleNamespace(redis=None))

    uow = _mock_uow()
    service = RuntimeConfigService(uow)

    initial = service.get_effective_config()
    assert initial.agent_fast_path_enabled is False
    assert initial.citation_mode_default == "off"
    assert initial.sources["AGENT_FAST_PATH_ENABLED"] == "env"

    admin_id = uuid4()
    updated = service.update_config(
        RuntimeConfigUpdate(agent_fast_path_enabled=True, citation_mode_default="verified"),
        actor_user_id=admin_id,
    )
    assert updated.agent_fast_path_enabled is True
    assert updated.citation_mode_default == "verified"
    assert updated.sources["AGENT_FAST_PATH_ENABLED"] == "db"
    assert updated.sources["CITATION_MODE_DEFAULT"] == "db"
    assert get_runtime_bool("AGENT_FAST_PATH_ENABLED") is True
    assert get_runtime_str("CITATION_MODE_DEFAULT") == "verified"

    reset = service.update_config(
        RuntimeConfigUpdate(reset_keys=["AGENT_FAST_PATH_ENABLED"]),
        actor_user_id=admin_id,
    )
    assert reset.agent_fast_path_enabled is False
    assert reset.sources["AGENT_FAST_PATH_ENABLED"] == "env"
    assert reset.sources["CITATION_MODE_DEFAULT"] == "db"


def test_require_admin_enforces_allowlist_and_prod_fail_closed(monkeypatch):
    user = SimpleNamespace(id=uuid4(), email="user@example.com")
    admin = SimpleNamespace(id=uuid4(), email="admin@example.com")

    monkeypatch.setattr(settings, "ADMIN_EMAILS", ["Admin@Example.com"])
    assert require_admin(admin) is admin
    with pytest.raises(HTTPException) as exc:
        require_admin(user)
    assert exc.value.status_code == 403

    monkeypatch.setattr(settings, "ADMIN_EMAILS", [])
    monkeypatch.setattr(settings, "APP_ENV", "prod")
    with pytest.raises(HTTPException) as prod_exc:
        require_admin(user)
    assert prod_exc.value.status_code == 403
