from datetime import datetime, timezone
from types import SimpleNamespace
from uuid import uuid4
from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException

from app.config.settings import settings
from app.schemas.dto.user_llm_key import UserLLMKeyCreate, UserLLMKeyResponse
from app.services.user.user_llm_key_service import UserLLMKeyService


def test_create_key_encrypts_secret_and_response_only_exposes_hint(monkeypatch):
    user_id = uuid4()
    repository = MagicMock()
    now = datetime.now(timezone.utc)

    def create(values):
        return SimpleNamespace(
            id=uuid4(),
            created_at=now,
            updated_at=now,
            **values,
        )

    repository.create.side_effect = create
    service = UserLLMKeyService(repository, uow=MagicMock())
    monkeypatch.setattr("app.services.user.user_llm_key_service.log_audit_event", MagicMock())

    item = service.create(
        user_id,
        UserLLMKeyCreate(provider="openai", label="Personal", api_key="sk-test-secret-1234"),
    )

    assert item.encrypted_api_key != "sk-test-secret-1234"
    assert item.key_hint == "…1234"
    response = UserLLMKeyResponse.model_validate(item)
    assert response.key_hint == "…1234"
    assert "encrypted_api_key" not in response.model_dump()
    assert "api_key" not in response.model_dump()


def test_user_cannot_delete_another_users_key():
    key = SimpleNamespace(id=uuid4(), user_id=uuid4(), provider="openai", key_hint="…abcd")
    repository = MagicMock()
    repository.get.return_value = key
    service = UserLLMKeyService(repository, uow=MagicMock())

    with pytest.raises(HTTPException) as error:
        service.delete(uuid4(), key.id)

    assert error.value.status_code == 404
    repository.hard_delete.assert_not_called()


@pytest.mark.anyio
async def test_refresh_discovered_models_uses_stored_credential(monkeypatch):
    user_id = uuid4()
    now = datetime.now(timezone.utc)
    repository = MagicMock()

    def create(values):
        return SimpleNamespace(id=uuid4(), created_at=now, updated_at=now, **values)

    repository.create.side_effect = create
    repository.update.side_effect = lambda item, changes: SimpleNamespace(**{**vars(item), **changes})
    service = UserLLMKeyService(repository, uow=MagicMock())
    monkeypatch.setattr("app.services.user.user_llm_key_service.log_audit_event", MagicMock())

    item = service.create(
        user_id,
        UserLLMKeyCreate(
            provider="openai",
            label="Personal",
            api_key="sk-test-secret-1234",
            discovered_models=[" gpt-5 ", "gpt-5", ""],
        ),
    )
    assert item.discovered_models == ["gpt-5"]
    assert item.discovered_at is not None

    repository.get.return_value = item
    captured: dict = {}

    class FakeDiscovery:
        async def list_models(self, request):
            captured.update(provider=request.provider, api_key=request.api_key, base_url=request.base_url)
            return SimpleNamespace(models=["gpt-5", "gpt-5-mini"])

    monkeypatch.setattr(
        "app.services.user.user_llm_key_service.ModelDiscoveryService", FakeDiscovery
    )
    updated = await service.refresh_discovered_models(user_id, item.id)

    assert captured == {"provider": "openai", "api_key": "sk-test-secret-1234", "base_url": None}
    assert updated.discovered_models == ["gpt-5", "gpt-5-mini"]
    assert updated.discovered_at is not None


def test_discovered_models_shared_across_rows_with_same_credential(monkeypatch):
    user_id = uuid4()
    now = datetime.now(timezone.utc)
    created_items: list = []
    repository = MagicMock()

    def create(values):
        item = SimpleNamespace(id=uuid4(), created_at=now, updated_at=now, **values)
        created_items.append(item)
        return item

    def update(item, changes):
        for key, value in changes.items():
            setattr(item, key, value)
        return item

    repository.create.side_effect = create
    repository.update.side_effect = update
    repository.list_for_user.return_value = created_items
    service = UserLLMKeyService(repository, uow=MagicMock())
    monkeypatch.setattr("app.services.user.user_llm_key_service.log_audit_event", MagicMock())

    first = service.create(
        user_id,
        UserLLMKeyCreate(
            provider="google",
            label="first",
            api_key="google-secret-shared",
            default_model="gemini-2.5-flash",
            discovered_models=["gemini-2.5-flash", "gemini-2.5-pro"],
        ),
    )
    second = service.create(
        user_id,
        UserLLMKeyCreate(
            provider="google",
            label="second",
            api_key="google-secret-shared",
            default_model="gemini-3.5-flash",
        ),
    )
    other = service.create(
        user_id,
        UserLLMKeyCreate(
            provider="google",
            label="other-credential",
            api_key="google-secret-different",
            default_model="gemini-2.5-flash",
        ),
    )

    listed = service.list_for_user(user_id)
    by_id = {item.id: item for item in listed}
    assert by_id[first.id].discovered_models == ["gemini-2.5-flash", "gemini-2.5-pro"]
    # Same credential -> shared list even though this row never fetched.
    assert by_id[second.id].discovered_models == ["gemini-2.5-flash", "gemini-2.5-pro"]
    # Different credential -> never inherits another credential's list.
    assert by_id[other.id].discovered_models == []


def test_production_custom_provider_url_rejects_loopback(monkeypatch):
    monkeypatch.setattr(settings, "APP_ENV", "prod")
    with pytest.raises(HTTPException) as error:
        UserLLMKeyService._validate_base_url("http://127.0.0.1:11434/v1")
    assert error.value.status_code == 400


def test_resolve_user_llm_config_none_key_id_does_not_autopick_personal_key():
    from app.core.encryption import encrypt_api_keys
    from app.services.user.llm_key_resolver import resolve_user_llm_config

    user_id = uuid4()
    nim_key = SimpleNamespace(
        id=uuid4(),
        user_id=user_id,
        provider="nvidia",
        label="kimi-k3.1-pro",
        base_url="https://integrate.api.nvidia.com/v1",
        default_model="moonshotai/kimi-k3.1-pro",
        encrypted_api_key=encrypt_api_keys({"api_key": "nvapi-secret-123"}),
        is_active=True,
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )
    uow = MagicMock()
    uow.users.get.return_value = SimpleNamespace(id=user_id, encrypted_custom_api_keys=None)
    uow.user_llm_keys.list_for_user.return_value = [nim_key]

    # Free mode (key_id=None) must stay on platform key and not leak personal keys.
    resolved_free = resolve_user_llm_config(uow, user_id, key_id=None)
    assert resolved_free.uses_user_key is False
    assert resolved_free.personal_config is None
    assert resolved_free.api_keys == {}

    # Explicit key_id selects that key.
    resolved_selected = resolve_user_llm_config(uow, user_id, key_id=nim_key.id)
    assert resolved_selected.uses_user_key is True
    assert resolved_selected.personal_config["key_id"] == str(nim_key.id)
    assert resolved_selected.personal_config["provider"] == "nvidia"

    # Unknown or inactive key_id must not silently fall back to another personal key.
    resolved_unknown = resolve_user_llm_config(uow, user_id, key_id=uuid4())
    assert resolved_unknown.uses_user_key is False
    assert resolved_unknown.personal_config is None


def test_configure_utf8_stdio_handles_vietnamese_logging(monkeypatch):
    import io
    import logging
    import sys
    from app.core.logger import configure_utf8_stdio

    raw_buf = io.BytesIO()
    wrapper = io.TextIOWrapper(raw_buf, encoding="cp1252", errors="strict")
    monkeypatch.setattr(sys, "stderr", wrapper)

    configure_utf8_stdio()
    handler = logging.StreamHandler(sys.stderr)
    record = logging.LogRecord(
        name="test_utf8",
        level=logging.ERROR,
        pathname=__file__,
        lineno=1,
        msg="Lỗi tiếng Việt: Câu trả lời dự phòng · không bị nuốt traceback",
        args=(),
        exc_info=None,
    )
    handler.emit(record)
    handler.flush()

    written = raw_buf.getvalue().decode("utf-8")
    assert "Lỗi tiếng Việt" in written
