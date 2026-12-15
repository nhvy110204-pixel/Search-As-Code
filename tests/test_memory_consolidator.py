"""M1 consolidator + MemoryService consistency tests.

Pure validation tests need no DB; integration tests use the real Postgres
test DB (SessionLocal) with gateway/Qdrant mocked, mirroring test_memory.py.
"""
from __future__ import annotations

import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy import select

from app.core.database import SessionLocal
from app.models.user import User
from app.models.user_memory import UserMemory
from app.services.agent.memory_consolidator import (
    BatchRejected,
    MemoryConsolidatorService,
    parse_ops,
    validate_ops,
)
from app.services.agent.memory_service import MemoryService, memory_content_hash
from app.shared.enums import MemoryType


# --------------------------------------------------------------------------
# Pure validation (no DB)
# --------------------------------------------------------------------------

def test_parse_ops_tolerates_legacy_string_list():
    ops = parse_ops('["User prefers urllib.", "Port is 8000."]')
    assert ops == [
        {"op": "add", "content": "User prefers urllib."},
        {"op": "add", "content": "Port is 8000."},
    ]


def test_parse_ops_tolerates_fenced_prose():
    ops = parse_ops('Here you go:\n```json\n[{"op":"delete","target_id":"x","reason":"stale"}]\n```')
    assert ops[0]["op"] == "delete"
    assert ops[0]["target_id"] == "x"


def test_validate_rejects_other_users_target():
    foreign = str(uuid.uuid4())
    with pytest.raises(BatchRejected):
        validate_ops(
            [{"op": "delete", "target_id": foreign, "reason": "stale"}],
            owned_ids=set(),
        )


def test_validate_rejects_conflicting_update_delete_batch():
    target = str(uuid.uuid4())
    with pytest.raises(BatchRejected):
        validate_ops(
            [
                {"op": "update", "target_id": target, "content": "new fact"},
                {"op": "delete", "target_id": target, "reason": "superseded"},
            ],
            owned_ids={target},
        )


def test_validate_rejects_overlong_content():
    with pytest.raises(BatchRejected):
        validate_ops([{"op": "add", "content": "x" * 501}], owned_ids=set())


def test_validate_dedupes_in_batch_adds():
    ops = validate_ops(
        [
            {"op": "add", "content": "same fact"},
            {"op": "add", "content": "same fact"},
        ],
        owned_ids=set(),
    )
    assert len(ops) == 1


# --------------------------------------------------------------------------
# DB integration (gateway + Qdrant mocked)
# --------------------------------------------------------------------------

@pytest.fixture
def db_session():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@pytest.fixture
def test_user(db_session):
    user = User(
        username=f"cons_{uuid.uuid4().hex[:8]}",
        email=f"cons_{uuid.uuid4().hex[:8]}@example.com",
        hashed_password="hashedpassword123",
        is_active=True,
    )
    db_session.add(user)
    db_session.commit()
    db_session.refresh(user)
    yield user
    db_session.query(UserMemory).filter(UserMemory.user_id == user.id).delete()
    db_session.delete(user)
    db_session.commit()


def _counting_embed(value: float):
    async def _embed(texts, **_kwargs):
        return [[value] * 1536 for _ in texts]

    return _embed


def _fake_embed_gateway():
    gateway = MagicMock()
    gateway.embed = AsyncMock(side_effect=_counting_embed(0.1))
    return gateway


def _fake_consolidator_gateway(content: str):
    gateway = MagicMock()
    response = MagicMock()
    response.content = content
    gateway.complete = AsyncMock(return_value=response)
    gateway.embed = AsyncMock(side_effect=_counting_embed(0.2))
    return gateway


def _seed_memory(db_session, user_id, content):
    row = UserMemory(
        user_id=user_id,
        memory_type=MemoryType.FACT,
        content=content,
        content_hash=memory_content_hash(content),
        embedding_id=uuid.uuid4(),
        is_active=True,
    )
    db_session.add(row)
    db_session.commit()
    db_session.refresh(row)
    return row


@pytest.mark.anyio
@patch("app.core.qdrant.qdrant_manager.search_vectors", return_value=[])
@patch("app.core.qdrant.qdrant_manager.upsert_vector")
@patch("app.services.agent.memory_service.get_llm_gateway")
async def test_save_memory_qdrant_failure_creates_no_row(
    mock_get_gateway, mock_upsert, _search, db_session, test_user
):
    mock_get_gateway.return_value = _fake_embed_gateway()
    mock_upsert.side_effect = RuntimeError("qdrant down")
    with pytest.raises(RuntimeError):
        await MemoryService.save_memory(
            db=None, user_id=test_user.id, content="unique fact about ports"
        )
    rows = db_session.scalars(
        select(UserMemory).where(UserMemory.user_id == test_user.id)
    ).all()
    assert rows == []


@pytest.mark.anyio
@patch("app.core.qdrant.qdrant_manager.search_vectors", return_value=[])
@patch("app.core.qdrant.qdrant_manager.upsert_vector")
@patch("app.services.agent.memory_service.get_llm_gateway")
async def test_save_memory_hash_dedup_idempotent(
    mock_get_gateway, mock_upsert, _search, db_session, test_user
):
    mock_get_gateway.return_value = _fake_embed_gateway()
    first = await MemoryService.save_memory(
        db=None, user_id=test_user.id, content="User likes short answers."
    )
    second = await MemoryService.save_memory(
        db=None, user_id=test_user.id, content="User likes short answers."
    )
    assert first == second
    rows = db_session.scalars(
        select(UserMemory).where(
            UserMemory.user_id == test_user.id, UserMemory.is_active.is_(True)
        )
    ).all()
    assert len(rows) == 1


@pytest.mark.anyio
@patch("app.core.qdrant.qdrant_manager.delete_vectors")
@patch("app.core.qdrant.qdrant_manager.search_vectors", return_value=[])
@patch("app.core.qdrant.qdrant_manager.upsert_vector")
@patch("app.services.agent.memory_consolidator.prepare_gateway_call")
@patch("app.services.agent.memory_service.get_llm_gateway")
async def test_consolidator_updates_old_preference_in_both_stores(
    mock_get_gateway, mock_prepare, mock_upsert, _search, mock_delete_vectors,
    db_session, test_user,
):
    mock_get_gateway.return_value = _fake_embed_gateway()
    old = _seed_memory(db_session, test_user.id, "Dev server port is 8000.")
    llm_content = (
        '[{"op":"update","target_id":"' + str(old.id) + '",'
        '"content":"Dev server port is 9000."},'
        '{"op":"add","layer":"l3_global","memory_type":"preference",'
        '"content":"User prefers concise answers."}]'
    )
    mock_prepare.return_value = (_fake_consolidator_gateway(llm_content), MagicMock())

    result = await MemoryConsolidatorService().consolidate(
        user_id=test_user.id,
        project_id=None,
        directive="Change the dev server port from 8000 to 9000",
        turn_summaries=[{"turn": 1, "action": "edit config", "outcome": "port 9000"}],
        source_task_id=str(uuid.uuid4()),
    )
    assert result["status"] == "applied", result
    assert result["updated"] == 1 and result["added"] == 1

    db_session.refresh(old)
    assert old.is_active is False  # audit trail kept, no longer recalled
    active = db_session.scalars(
        select(UserMemory).where(
            UserMemory.user_id == test_user.id, UserMemory.is_active.is_(True)
        )
    ).all()
    contents = {r.content for r in active}
    assert "Dev server port is 9000." in contents
    assert "User prefers concise answers." in contents
    assert "Dev server port is 8000." not in contents
    # Vector side: new vectors upserted, stale vector deleted after commit.
    assert mock_upsert.call_count == 2
    mock_delete_vectors.assert_called_once()
    delete_kwargs_ids = mock_delete_vectors.call_args.args[-1]
    assert old.embedding_id in delete_kwargs_ids


@pytest.mark.anyio
@patch("app.core.qdrant.qdrant_manager.search_vectors", return_value=[])
@patch("app.core.qdrant.qdrant_manager.upsert_vector")
@patch("app.services.agent.memory_consolidator.prepare_gateway_call")
@patch("app.services.agent.memory_service.get_llm_gateway")
async def test_consolidator_rejects_foreign_target_batch(
    mock_get_gateway, mock_prepare, mock_upsert, _search, db_session, test_user
):
    mock_get_gateway.return_value = _fake_embed_gateway()
    foreign_id = str(uuid.uuid4())
    llm_content = (
        '[{"op":"delete","target_id":"' + foreign_id + '","reason":"stale"},'
        '{"op":"add","layer":"l3_global","memory_type":"fact","content":"must not be saved"}]'
    )
    mock_prepare.return_value = (_fake_consolidator_gateway(llm_content), MagicMock())

    result = await MemoryConsolidatorService().consolidate(
        user_id=test_user.id,
        project_id=None,
        directive="clean up memory",
        turn_summaries=[{"turn": 1, "action": "x", "outcome": "y"}],
    )
    assert result["status"] == "rejected"
    rows = db_session.scalars(
        select(UserMemory).where(UserMemory.user_id == test_user.id)
    ).all()
    assert rows == []  # whole batch rejected, nothing partially applied
    mock_upsert.assert_not_called()
