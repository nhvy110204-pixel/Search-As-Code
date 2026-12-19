"""M2 tests: L1 stamps (days_ago/dedup), project isolation, planner blocks,
preparer chat stamp, and label sanitization."""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy import select

from app.core.database import SessionLocal
from app.models.chat_session import ChatSession
from app.models.memory_event import MemoryEvent
from app.models.project import Project
from app.models.user import User
from app.models.user_memory import UserMemory
from app.schemas.dto.memory import MemoryEventResponseDTO, MemoryRecallContextDTO
from app.services.agent.memory_service import MemoryService, memory_content_hash
from app.services.agent.memory_stamps import sanitize_stamp_label
from app.services.agent.steps.planner import planner_node
from app.services.chat.preparer import ChatStreamPreparer
from app.shared.enums import MemorySurface, MemoryType


@pytest.fixture
def db_session():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@pytest.fixture
def user_and_projects(db_session):
    user = User(
        username=f"m2_{uuid.uuid4().hex[:8]}",
        email=f"m2_{uuid.uuid4().hex[:8]}@example.com",
        hashed_password="hashed",
        is_active=True,
    )
    db_session.add(user)
    db_session.flush()
    projects = []
    for name in ("alpha", "beta"):
        project = Project(owner_user_id=user.id, name=f"p{name}-{uuid.uuid4().hex[:6]}", settings={})
        db_session.add(project)
        projects.append(project)
    db_session.commit()
    for project in projects:
        db_session.refresh(project)
    yield user, projects[0], projects[1]
    db_session.query(MemoryEvent).filter(MemoryEvent.user_id == user.id).delete()
    db_session.query(UserMemory).filter(UserMemory.user_id == user.id).delete()
    db_session.delete(projects[0])
    db_session.delete(projects[1])
    db_session.delete(user)
    db_session.commit()


def _stamp(db_session, user_id, surface, label, project_id, days_ago):
    row = MemoryEvent(
        user_id=user_id,
        project_id=project_id,
        surface=surface,
        label=label,
        created_at=datetime.now(timezone.utc) - timedelta(days=days_ago),
        updated_at=datetime.now(timezone.utc) - timedelta(days=days_ago),
    )
    db_session.add(row)
    db_session.commit()
    return row


def _fake_gateway():
    gateway = MagicMock()

    async def _embed(texts, **_kwargs):
        return [[0.1] * 1536 for _ in texts]

    gateway.embed = AsyncMock(side_effect=_embed)
    return gateway


@pytest.mark.anyio
@patch("app.core.qdrant.qdrant_manager.search_vectors", return_value=[])
@patch("app.services.agent.memory_service.get_llm_gateway")
async def test_recall_context_l1_days_ago_dedup_and_scope(
    mock_get_gateway, _search, db_session, user_and_projects
):
    mock_get_gateway.return_value = _fake_gateway()
    user, project_a, project_b = user_and_projects
    _stamp(db_session, user.id, MemorySurface.CHAT, "asked about ports", project_a.id, 6)
    _stamp(db_session, user.id, MemorySurface.CHAT, "asked about ports", project_a.id, 0)
    _stamp(db_session, user.id, MemorySurface.PREFERENCE, "updated preferences: theme", None, 2)
    _stamp(db_session, user.id, MemorySurface.CHAT, "beta secret topic", project_b.id, 0)
    _stamp(db_session, user.id, MemorySurface.CHAT, "ancient topic", project_a.id, 30)

    context = await MemoryService.recall_context(
        user_id=user.id, project_id=str(project_a.id), query=""
    )
    labels = [(s.surface.value, s.label, s.days_ago) for s in context.l1_recent]
    # Dedup keeps newest "asked about ports" (0d); global preference visible;
    # other-project and out-of-window stamps excluded.
    assert ("chat", "asked about ports", 0) in labels
    assert ("preference", "updated preferences: theme", 2) in labels
    assert all(label != "beta secret topic" for _, label, _ in labels)
    assert all(label != "ancient topic" for _, label, _ in labels)
    assert sum(1 for _, label, _ in labels if label == "asked about ports") == 1


@pytest.mark.anyio
@patch("app.core.qdrant.qdrant_manager.search_vectors", return_value=[])
@patch("app.services.agent.memory_service.get_llm_gateway")
async def test_recall_candidates_project_isolation(
    mock_get_gateway, _search, db_session, user_and_projects
):
    mock_get_gateway.return_value = _fake_gateway()
    user, project_a, project_b = user_and_projects

    def seed(content, project_id):
        row = UserMemory(
            user_id=user.id,
            project_id=project_id,
            memory_type=MemoryType.FACT,
            content=content,
            content_hash=memory_content_hash(content),
            embedding_id=uuid.uuid4(),
            is_active=True,
        )
        db_session.add(row)
        db_session.commit()

    seed("alpha uses port 8000", project_a.id)
    seed("beta uses port 9000", project_b.id)
    seed("user likes python", None)

    candidates = await MemoryService.recall_candidates(
        user_id=user.id, project_id=str(project_a.id), query="", k=10
    )
    contents = {c["content"] for c in candidates}
    assert "alpha uses port 8000" in contents
    assert "user likes python" in contents
    assert "beta uses port 9000" not in contents


@pytest.mark.anyio
@patch("app.services.agent.memory_service.MemoryService.recall_context", new_callable=AsyncMock)
async def test_planner_injects_three_blocks(mock_recall, tmp_path):
    mock_recall.return_value = MemoryRecallContextDTO(
        l1_recent=[
            MemoryEventResponseDTO(
                id=uuid.uuid4(), user_id=uuid.uuid4(), project_id=None,
                surface=MemorySurface.CHAT, label="asked about retries", days_ago=1,
                created_at=datetime.now(timezone.utc),
            )
        ],
        l2_project=["Project A pins port 8000."],
        l3_global=["User prefers short answers."],
    )
    state = {
        "task_id": "planner-test-task",
        "state_dir": str(tmp_path),
        "directive": "what port?",
        "user_id": str(uuid.uuid4()),
        "project_id": str(uuid.uuid4()),
        "domain_context": None,
        "constraints": [],
        "messages": [],
    }
    with patch(
        "app.services.agent.steps.planner.run_db_task",
        new_callable=AsyncMock,
        return_value={"theme": "dark"},
    ):
        result = await planner_node(state)
    prompt = result["messages"][1].content
    assert "L1 — Recent Activity" in prompt
    assert "[chat, 1d ago] asked about retries" in prompt
    assert "L2 — Project Memory" in prompt
    assert "Project A pins port 8000." in prompt
    assert "Explicit User Preferences (authoritative" in prompt
    assert "L3 — User Profile (inferred)" in prompt
    assert "User prefers short answers." in prompt
    mock_recall.assert_awaited_once()


@pytest.mark.anyio
@patch("app.services.agent.memory_service.MemoryService.recall_context", new_callable=AsyncMock)
async def test_planner_without_user_skips_recall(mock_recall, tmp_path):
    state = {
        "task_id": "planner-test-task-2",
        "state_dir": str(tmp_path),
        "directive": "hello",
        "user_id": None,
        "project_id": None,
        "domain_context": None,
        "constraints": [],
        "messages": [],
    }
    result = await planner_node(state)
    mock_recall.assert_not_awaited()
    assert "L1 — Recent Activity" not in result["messages"][1].content


def test_sanitize_stamp_label_redacts_and_truncates():
    label = sanitize_stamp_label("deploy with sk-abcdefgh12345678token and Bearer abc.def.ghi happened\nnext line", limit=40)
    assert "sk-" not in label
    assert "\n" not in label
    assert len(label) <= 40


def test_preparer_records_chat_stamp(db_session, user_and_projects):
    user, project_a, _ = user_and_projects
    session = ChatSession(user_id=user.id, project_id=project_a.id, title="t")
    db_session.add(session)
    db_session.commit()
    db_session.refresh(session)

    preparer = ChatStreamPreparer(db_session)
    preparer.prepare_messages(session.id, None, "how do retries work in this repo?", user.id)

    stamps = db_session.scalars(
        select(MemoryEvent).where(
            MemoryEvent.user_id == user.id, MemoryEvent.surface == MemorySurface.CHAT
        )
    ).all()
    assert len(stamps) == 1
    assert stamps[0].label == "how do retries work in this repo?"
    assert stamps[0].project_id == project_a.id


@pytest.mark.anyio
async def test_post_answer_memory_extraction_schedules_synthetic_turn(user_and_projects):
    """Non-loop routes (direct fallback) bypass the loop's memory step; the
    stream service must schedule extraction itself with a synthetic turn
    summary (regression: facts stated on fallback turns were never learned)."""
    import asyncio as _asyncio
    from types import SimpleNamespace

    from app.services.chat.stream import ChatStreamService

    user, project_a, _ = user_and_projects
    captured = {}

    async def fake_extractor(state, config=None):
        captured["state"] = state
        captured["config"] = config
        return {}

    service = object.__new__(ChatStreamService)
    prepared = SimpleNamespace(
        user_id=user.id,
        project_id=project_a.id,
        run_id=uuid.uuid4(),
        sac_task_id=None,
    )
    runner_config = {"configurable": {"user_api_keys": {}, "user_llm_config": None}}
    with patch(
        "app.services.agent.steps.memory_extractor.memory_extractor_node",
        side_effect=fake_extractor,
    ):
        service._schedule_post_answer_memory_extraction(
            prepared=prepared,
            directive_text="Tôi thuộc phòng Kỹ thuật",
            answer_text="Đã ghi nhận.",
            runner_config=runner_config,
        )
        await _asyncio.sleep(0.05)

    assert captured["config"] is runner_config
    state = captured["state"]
    assert state["user_id"] == str(user.id)
    assert state["project_id"] == str(project_a.id)
    assert state["turn_summaries"][0]["action"] == "chat_answer"
    assert "phòng Kỹ thuật" in state["turn_summaries"][0]["outcome"]


def test_delta_text_from_event_extracts_message_delta_only():
    from app.services.chat.stream import _delta_text_from_event

    assert _delta_text_from_event(
        {"event": "message.delta", "data": {"content": "hello"}}
    ) == "hello"
    assert _delta_text_from_event(
        {"event": "message.delta", "data": '{"content": "world"}'}
    ) == "world"
    assert _delta_text_from_event(
        {"event": "agent.plan", "data": {"content": "ignored"}}
    ) == ""
    assert _delta_text_from_event({"event": "message.done", "data": {"content": "x"}}) == ""
    assert _delta_text_from_event("not-a-dict") == ""
