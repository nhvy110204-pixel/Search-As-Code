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
