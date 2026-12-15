"""M3 controller unit tests (service mocked): DTO shaping + ownership->404."""
from __future__ import annotations

import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException

from app.api.controllers.memory import delete_memory, list_memories, update_memory
from app.schemas.dto.memory import UserMemoryUpdateRequestDTO


def _request():
    return SimpleNamespace(
        client=SimpleNamespace(host="127.0.0.1"),
        headers={"user-agent": "pytest"},
    )


def _row_dict(user_id, content="likes python"):
    now = "2026-12-14T00:00:00+00:00"
    return {
        "id": str(uuid.uuid4()),
        "user_id": str(user_id),
        "project_id": None,
        "memory_layer": "l3_global",
        "memory_type": "preference",
        "content": content,
        "content_hash": "abc123",
        "is_active": True,
        "embedding_id": str(uuid.uuid4()),
        "source_task_id": None,
        "last_accessed_at": None,
        "created_at": now,
        "updated_at": now,
    }


@pytest.mark.anyio
@patch("app.api.controllers.memory.MemoryService.list_memories", new_callable=AsyncMock)
async def test_list_memories_returns_dto(mock_list):
    user_id = uuid.uuid4()
    mock_list.return_value = ([_row_dict(user_id)], 1)
    result = await list_memories(
        request=_request(),
        page=1, page_size=20, project_id=None, layer=None, is_active=True,
        current_user=SimpleNamespace(id=user_id),
    )
    assert result.total == 1
    assert result.items[0].content == "likes python"
    assert result.items[0].user_id == user_id
    mock_list.assert_awaited_once()
    assert mock_list.await_args.kwargs["is_active"] is True
    assert mock_list.await_args.kwargs["skip"] == 0


@pytest.mark.anyio
@patch("app.api.controllers.memory.MemoryService.update_memory", new_callable=AsyncMock)
async def test_update_memory_other_user_returns_404(mock_update):
    mock_update.return_value = None  # service ownership check failed
    with pytest.raises(HTTPException) as exc:
        await update_memory(
            memory_id=uuid.uuid4(),
            payload=UserMemoryUpdateRequestDTO(content="hijacked"),
            request=_request(),
            current_user=SimpleNamespace(id=uuid.uuid4()),
            db=MagicMock(),
        )
    assert exc.value.status_code == 404


@pytest.mark.anyio
@patch("app.api.controllers.memory.log_audit_event")
@patch("app.api.controllers.memory.MemoryService.update_memory", new_callable=AsyncMock)
async def test_update_memory_success_audits_without_content(mock_update, mock_audit):
    user_id = uuid.uuid4()
    row = _row_dict(user_id, content="likes rust now")
    mock_update.return_value = row
    result = await update_memory(
        memory_id=uuid.UUID(row["id"]),
        payload=UserMemoryUpdateRequestDTO(content="likes rust now"),
        request=_request(),
        current_user=SimpleNamespace(id=user_id),
        db=MagicMock(),
    )
    assert result.content == "likes rust now"
    audit_kwargs = mock_audit.call_args.kwargs
    assert audit_kwargs["action"] == "memory.update"
    assert "likes rust now" not in str(audit_kwargs["context"])


@pytest.mark.anyio
@patch("app.api.controllers.memory.MemoryService.delete_memory", new_callable=AsyncMock)
async def test_delete_memory_other_user_returns_404(mock_delete):
    mock_delete.return_value = False
    with pytest.raises(HTTPException) as exc:
        await delete_memory(
            memory_id=uuid.uuid4(),
            request=_request(),
            current_user=SimpleNamespace(id=uuid.uuid4()),
            db=MagicMock(),
        )
    assert exc.value.status_code == 404


@pytest.mark.anyio
@patch("app.api.controllers.memory.log_audit_event")
@patch("app.api.controllers.memory.MemoryService.delete_memory", new_callable=AsyncMock)
async def test_delete_memory_success_returns_none_and_audits(mock_delete, mock_audit):
    mock_delete.return_value = True
    result = await delete_memory(
        memory_id=uuid.uuid4(),
        request=_request(),
        current_user=SimpleNamespace(id=uuid.uuid4()),
        db=MagicMock(),
    )
    assert result is None
    assert mock_audit.call_args.kwargs["action"] == "memory.delete"
