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
    repository.unset_other_defaults.return_value = None
    service = UserLLMKeyService(repository, uow=MagicMock())
    monkeypatch.setattr("app.services.user.user_llm_key_service.log_audit_event", MagicMock())

    item = service.create(
        user_id,
        UserLLMKeyCreate(provider="openai", label="Personal", api_key="sk-test-secret-1234", is_default=True),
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


def test_production_custom_provider_url_rejects_loopback(monkeypatch):
    monkeypatch.setattr(settings, "APP_ENV", "prod")
    with pytest.raises(HTTPException) as error:
        UserLLMKeyService._validate_base_url("http://127.0.0.1:11434/v1")
    assert error.value.status_code == 400
