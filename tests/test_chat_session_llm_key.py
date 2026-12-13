from types import SimpleNamespace
from uuid import uuid4
from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException

from app.schemas.dto.chat_session import ChatSessionUpdate
from app.services.chat.chat_session import ChatSessionService


def _service(session, key_owner_id=None, key_exists=True):
    repository = MagicMock()
    repository.get.return_value = session
    uow = MagicMock()
    uow.user_llm_keys.get.return_value = (
        SimpleNamespace(id=session.llm_key_id, user_id=key_owner_id)
        if key_exists else None
    )
    service = ChatSessionService(repository=repository, uow=uow)
    return service, repository


def test_update_owned_binds_key_owned_by_user():
    user_id = uuid4()
    key_id = uuid4()
    session = SimpleNamespace(id=uuid4(), user_id=user_id, llm_key_id=None)
    service, repository = _service(session, key_owner_id=user_id)

    updated = service.update_owned(
        session_id=session.id,
        user_id=user_id,
        payload=ChatSessionUpdate(llm_key_id=key_id),
    )

    # Key-only changes go through the preference path that preserves updated_at.
    repository.update_llm_key.assert_called_once()
    assert repository.update_llm_key.call_args[0][1] == key_id
    repository.update.assert_not_called()


def test_update_owned_rejects_foreign_key():
    user_id = uuid4()
    other_user_id = uuid4()
    session = SimpleNamespace(id=uuid4(), user_id=user_id, llm_key_id=None)
    service, repository = _service(session, key_owner_id=other_user_id)

    with pytest.raises(HTTPException) as error:
        service.update_owned(
            session_id=session.id,
            user_id=user_id,
            payload=ChatSessionUpdate(llm_key_id=uuid4()),
        )

    assert error.value.status_code == 400
    repository.update.assert_not_called()


def test_update_owned_allows_clearing_key():
    user_id = uuid4()
    session = SimpleNamespace(id=uuid4(), user_id=user_id, llm_key_id=uuid4())
    service, repository = _service(session, key_owner_id=user_id)

    service.update_owned(
        session_id=session.id,
        user_id=user_id,
        payload=ChatSessionUpdate(llm_key_id=None),
    )

    repository.update_llm_key.assert_called_once()
    assert repository.update_llm_key.call_args[0][1] is None
    repository.update.assert_not_called()


def test_update_owned_title_and_key_uses_regular_update():
    user_id = uuid4()
    key_id = uuid4()
    session = SimpleNamespace(id=uuid4(), user_id=user_id, llm_key_id=None)
    service, repository = _service(session, key_owner_id=user_id)

    service.update_owned(
        session_id=session.id,
        user_id=user_id,
        payload=ChatSessionUpdate(title="Đổi tên", llm_key_id=key_id),
    )

    repository.update.assert_called_once()
    assert repository.update.call_args[0][1] == {"title": "Đổi tên", "llm_key_id": key_id}
    repository.update_llm_key.assert_not_called()


def test_update_owned_rejects_session_of_another_user():
    user_id = uuid4()
    session = SimpleNamespace(id=uuid4(), user_id=uuid4(), llm_key_id=None)
    service, repository = _service(session)

    with pytest.raises(HTTPException) as error:
        service.update_owned(
            session_id=session.id,
            user_id=user_id,
            payload=ChatSessionUpdate(title="hack"),
        )

    assert error.value.status_code == 404
    repository.update.assert_not_called()
