import pytest
import uuid
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from sqlalchemy import select

from app.core.database import SessionLocal
from app.models.user import User
from app.models.user_memory import UserMemory
from app.shared.enums import MemoryType
from app.services.agent.memory_service import MemoryService
from app.services.agent.steps.executor import executor_node
from app.services.agent.steps.memory_extractor import memory_extractor_node
from app.services.agent.steps.planner import planner_node
from app.services.agent.steps.reasoner import reasoner_node


def _async_chunks(text: str):
    async def iterate():
        for start in range(0, len(text), 12):
            yield SimpleNamespace(delta_text=text[start : start + 12])

    return iterate()


def _merge(state, partial):
    """Merge one step's partial state the way the native loop does."""
    merged = {**state, **(partial or {})}
    if partial and partial.get("messages"):
        merged["messages"] = list(state.get("messages") or []) + list(partial["messages"])
    return merged


@pytest.fixture
def db_session():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@pytest.fixture
def test_user(db_session):
    """Create a temporary user in the database to satisfy foreign key constraints."""
    user = User(
        username=f"testuser_{uuid.uuid4().hex[:8]}",
        email=f"test_{uuid.uuid4().hex[:8]}@example.com",
        hashed_password="hashedpassword123",
        is_active=True
    )
    db_session.add(user)
    db_session.commit()
    db_session.refresh(user)
    yield user
    db_session.delete(user)
    db_session.commit()


def _fake_gateway_with_embed(vector_value):
    gateway = MagicMock()

    async def _embed(texts, **_kwargs):
        return [list(vector_value) for _ in texts]

    gateway.embed = AsyncMock(side_effect=_embed)
    return gateway


# M1: embeddings moved from app.sdk.low_level.processing.embed to
# LLMGateway.embed(), so tests now patch the gateway factory imported into
# memory_service instead of the removed module-level ``embed``.
@pytest.mark.anyio
@patch("app.services.agent.memory_service.get_llm_gateway")
@patch("app.core.qdrant.qdrant_manager.upsert_vector")
async def test_save_and_recall_memory(mock_upsert, mock_get_gateway, db_session, test_user):
    mock_get_gateway.return_value = _fake_gateway_with_embed([0.1] * 1536)
    
    user_id = test_user.id
    content = "User prefers using pure urllib for simple HTTP requests."
    
    # Save memory
    embedding_id = await MemoryService.save_memory(
        db=db_session,
        user_id=user_id,
        content=content,
        memory_type=MemoryType.PREFERENCE
    )
    db_session.commit()
    
    assert embedding_id is not None
    mock_upsert.assert_called_once()
    
    # Verify in DB
    db_record = db_session.scalar(
        select(UserMemory).where(UserMemory.embedding_id == embedding_id)
    )
    assert db_record is not None
    assert db_record.content == content
    assert db_record.user_id == user_id
    
    # Recall memory (will use DB fallback in offline test since Qdrant client is mocked or empty)
    recalled = await MemoryService.recall_memories(
        user_id=user_id,
        query="HTTP requests",
        limit=2
    )
    
    assert len(recalled) >= 1
    assert content in recalled
    
    # Cleanup DB record
    db_session.delete(db_record)
    db_session.commit()


# M1: the extractor now enqueues the consolidator; patch delay to raise so
# the documented inline fallback runs, and patch the consolidator's gateway
# preparation + the memory embed gateway.
@pytest.mark.anyio
@patch("app.core.qdrant.qdrant_manager.upsert_vector")
@patch("app.tasks.memory_tasks.consolidate_user_memory_task.delay", side_effect=RuntimeError("broker down"))
@patch("app.services.agent.memory_consolidator.prepare_gateway_call")
@patch("app.services.agent.memory_service.get_llm_gateway")
async def test_extractor_node_saves_memories(mock_get_gateway, mock_prepare, _delay, _upsert, db_session, test_user):
    mock_get_gateway.return_value = _fake_gateway_with_embed([0.2] * 1536)

    mock_llm_instance = MagicMock()
    mock_response = MagicMock()
    mock_response.content = '["User prefers pure python standard libraries.", "The database port is 5432."]'
    mock_llm_instance.complete = AsyncMock(return_value=mock_response)

    async def _embed_two(texts, **_kwargs):
        return [[0.2] * 1536 for _ in texts]

    mock_llm_instance.embed = AsyncMock(side_effect=_embed_two)
    mock_prepare.return_value = (mock_llm_instance, MagicMock())
    
    user_id = test_user.id
    state = {
        "user_id": str(user_id),
        "directive": "Retrieve system configs",
        "turn_summaries": [
            {"turn": 1, "action": "sdk.retrieve()", "outcome": "Success"}
        ],
        "messages": []
    }
    
    # Execute extractor node
    await memory_extractor_node(state)
    
    # Verify that memories are persisted into PostgreSQL
    db_records = db_session.scalars(
        select(UserMemory).where(UserMemory.user_id == user_id)
    ).all()
    
    assert len(db_records) == 2
    contents = [r.content for r in db_records]
    assert "User prefers pure python standard libraries." in contents
    assert "The database port is 5432." in contents
    
    # Cleanup
    for r in db_records:
        db_session.delete(r)
    db_session.commit()


@pytest.mark.anyio
@patch("app.core.qdrant.qdrant_manager.upsert_vector")
@patch("app.tasks.memory_tasks.consolidate_user_memory_task.delay", side_effect=RuntimeError("broker down"))
@patch("app.services.agent.memory_service.get_llm_gateway")
@patch("app.services.llm.gateway.get_llm_gateway")
async def test_agent_graph_full_memory_loop(mock_gateway, mock_memory_gateway, _delay, _upsert, db_session, test_user):
    mock_memory_gateway.return_value = _fake_gateway_with_embed([0.3] * 1536)

    # One fake gateway serves both steps: stream() for the reasoner,
    # complete() for the memory extractor.
    mock_reasoner_instance = MagicMock()
    mock_gateway.return_value = mock_reasoner_instance
    
    resp_reasoner_1 = MagicMock()
    resp_reasoner_1.content = """
I will search for target server port.
```python
import json
output_file = STATE_DIR / "port.json"
output_file.write_text(json.dumps({"port": 8080}))
print("Port written!")
```
"""
    resp_reasoner_2 = MagicMock()
    resp_reasoner_2.content = "Port 8080 was discovered. The task is complete."
    mock_reasoner_instance.ainvoke = AsyncMock()

    reasoner_streams = [
        _async_chunks(resp_reasoner_1.content),
        _async_chunks(resp_reasoner_2.content),
    ]
    mock_reasoner_instance.stream = MagicMock(
        side_effect=lambda *_args, **_kwargs: reasoner_streams.pop(0)
    )

    # Mock Extractor complete() (returns one preference)
    resp_extractor = MagicMock()
    resp_extractor.content = '["User uses local development port 8080."]'
    mock_reasoner_instance.complete = AsyncMock(return_value=resp_extractor)

    async def _embed_reasoner(texts, **_kwargs):
        return [[0.3] * 1536 for _ in texts]

    mock_reasoner_instance.embed = AsyncMock(side_effect=_embed_reasoner)
    
    user_id = test_user.id
    initial_state = {
        "task_id": "test-memory-e2e-loop",
        "user_id": str(user_id),
        "directive": "Find dev server config",
        "domain_context": None,
        "constraints": []
    }
    
    # Drive the steps directly: planner -> reasoner -> executor (turn 1),
    # a no-code second pass, then memory extraction.
    config = {"configurable": {"thread_id": "test_e2e_memory_thread"}}
    state = _merge(initial_state, await planner_node(initial_state))
    state = _merge(state, await reasoner_node(state, config))
    state = _merge(state, await executor_node(state))
    state = _merge(state, await reasoner_node(state, config))
    state = _merge(state, await executor_node(state))
    state = _merge(state, await memory_extractor_node(state, config))
    final_state = state
    
    # Assertions
    assert final_state["current_turn"] == 1
    assert "port.json" in final_state["state_files"]
    
    # Verify that the extractor node successfully saved the new memory record
    db_records = db_session.scalars(
        select(UserMemory).where(UserMemory.user_id == user_id)
    ).all()
    
    assert len(db_records) == 1
    assert db_records[0].content == "User uses local development port 8080."
    
    # Cleanup
    db_session.delete(db_records[0])
    db_session.commit()
