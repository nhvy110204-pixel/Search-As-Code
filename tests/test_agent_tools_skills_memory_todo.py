"""skill.list/skill.read, memory.remember, todo.write tools + FacetTracker todos."""
from __future__ import annotations

import uuid

import pytest

from app.core.llm.types import LLMError
from app.services.agent.facet_tracker import FacetTracker
from app.services.agent.tools.catalog import skills_memory_todo as smt
from app.services.agent.tools.contract import ToolContext, ToolMode
from app.services.agent.tools.registry import AgentToolRegistry
from app.shared.enums import MemoryLayer, MemoryType


class _AuditFake:
    rows = []

    @staticmethod
    async def record_start(**kwargs):
        row = {"id": uuid.uuid4(), **kwargs, "status": "started"}
        _AuditFake.rows.append(row)
        return row["id"]

    @staticmethod
    async def settle(call_id, **kwargs):
        return True


@pytest.fixture(autouse=True)
def _fake_audit(monkeypatch):
    _AuditFake.rows = []
    monkeypatch.setattr("app.services.agent.tools.registry.ToolCallAuditService", _AuditFake)


def _ctx(**kw):
    base = dict(
        user_id=uuid.uuid4(), project_id=uuid.uuid4(),
        run_id=uuid.uuid4(), task_id=uuid.uuid4(), turn_number=1,
    )
    base.update(kw)
    return ToolContext(**base)


def _registry() -> AgentToolRegistry:
    registry = AgentToolRegistry()
    smt.register_skills_memory_todo_tools(registry.register)
    return registry


def _write_skill(root, name, text):
    skill_dir = root / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(text, encoding="utf-8")


@pytest.fixture
def skills_dir(tmp_path, monkeypatch):
    root = tmp_path / "skills"
    root.mkdir()
    monkeypatch.setenv("AGENT_SKILLS_DIR", str(root))
    return root


# --------------------------------------------------------------------------- registration

def test_register_registers_four_tools_with_hints():
    tools = {}
    smt.register_skills_memory_todo_tools(lambda td: tools.__setitem__(td.name, td))

    assert set(tools) == {"skill.list", "skill.read", "memory.remember", "todo.write"}
    for definition in tools.values():
        assert definition.mode is ToolMode.MODEL_CALLABLE
        assert definition.when_to_use
        assert definition.input_format
        assert definition.guideline
        assert definition.note
        assert definition.phase in {"exploration", "expansion"}

    assert tools["skill.list"].phase == "exploration"
    assert tools["skill.read"].phase == "exploration"
    assert tools["skill.read"].concurrency_safe is True
    assert tools["skill.list"].concurrency_safe is True
    assert tools["memory.remember"].phase == "exploration"
    assert tools["memory.remember"].concurrency_safe is False
    assert tools["memory.remember"].read_only is False
    assert tools["todo.write"].phase == "expansion"
    assert tools["todo.write"].concurrency_safe is False
    assert tools["todo.write"].read_only is False


# --------------------------------------------------------------------------- skills

@pytest.mark.anyio
async def test_skill_list_sorted_and_read(skills_dir):
    _write_skill(skills_dir, "zeta", "Zeta guidance")
    _write_skill(skills_dir, "alpha-guide", "Alpha guidance\nline two")
    (skills_dir / "no-skill-md").mkdir()
    _write_skill(skills_dir, "Bad Name", "must be excluded")
    (skills_dir / "stray.txt").write_text("not a skill", encoding="utf-8")

    registry = _registry()
    listed = await registry.execute("skill.list", _ctx(), {})
    assert listed.success is True
    assert listed.metadata["skills"] == ["alpha-guide", "zeta"]

    read = await registry.execute("skill.read", _ctx(), {"name": "alpha-guide"})
    assert read.success is True
    assert read.content == "Alpha guidance\nline two"
    assert read.metadata["truncated"] is False


@pytest.mark.anyio
async def test_skill_read_truncates_at_8000(skills_dir):
    _write_skill(skills_dir, "long-skill", "x" * 9000)
    read = await _registry().execute("skill.read", _ctx(), {"name": "long-skill"})
    assert read.success is True
    assert len(read.content) == 8000
    assert read.metadata["truncated"] is True
    assert read.metadata["total_chars"] == 9000


@pytest.mark.anyio
async def test_skill_read_traversal_and_unknown_blocked(skills_dir, tmp_path):
    _write_skill(skills_dir, "real-skill", "real guidance")
    (tmp_path / "secret").mkdir()
    (tmp_path / "secret" / "SKILL.md").write_text("TOP SECRET", encoding="utf-8")

    registry = _registry()
    for bad_name in ("../secret", "..\\secret", "a/b", "Bad Name", "does-not-exist"):
        result = await registry.execute("skill.read", _ctx(), {"name": bad_name})
        assert result.success is False, bad_name
        assert "TOP SECRET" not in result.content
        assert "real-skill" in result.content  # available skills are listed
        assert result.metadata["available_skills"] == ["real-skill"]

    # Empty name is rejected at args validation, before the handler runs.
    empty = await registry.execute("skill.read", _ctx(), {"name": ""})
    assert empty.success is False


@pytest.mark.anyio
async def test_skill_list_missing_dir_is_empty(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_SKILLS_DIR", str(tmp_path / "missing"))
    listed = await _registry().execute("skill.list", _ctx(), {})
    assert listed.success is True
    assert listed.metadata["skills"] == []


# --------------------------------------------------------------------------- memory.remember

class _FakeMemoryService:
    captured: dict = {}
    error: Exception | None = None
    result_id = uuid.UUID("12345678-1234-5678-1234-567812345678")

    @staticmethod
    async def save_memory(db=None, user_id=None, content=None, memory_type=None,
                          project_id=None, layer=None, **kwargs):
        _FakeMemoryService.captured = {
            "db": db, "user_id": user_id, "content": content,
            "memory_type": memory_type, "project_id": project_id, "layer": layer,
            **kwargs,
        }
        if _FakeMemoryService.error is not None:
            raise _FakeMemoryService.error
        return _FakeMemoryService.result_id


@pytest.fixture
def fake_memory(monkeypatch):
    _FakeMemoryService.captured = {}
    _FakeMemoryService.error = None
    monkeypatch.setattr(smt, "MemoryService", _FakeMemoryService)
    return _FakeMemoryService


@pytest.mark.anyio
async def test_memory_remember_global_scope(fake_memory):
    ctx = _ctx()
    result = await _registry().execute(
        "memory.remember", ctx,
        {"content": "User likes concise answers", "scope": "global"},
    )
    assert result.success is True
    captured = fake_memory.captured
    assert captured["db"] is None
    assert captured["user_id"] == ctx.user_id
    assert captured["content"] == "User likes concise answers"
    assert captured["memory_type"] is MemoryType.FACT
    assert captured["project_id"] is None
    assert captured["layer"] is MemoryLayer.L3_GLOBAL
    assert result.metadata["embedding_id"] == str(fake_memory.result_id)


@pytest.mark.anyio
async def test_memory_remember_project_scope(fake_memory):
    ctx = _ctx()
    result = await _registry().execute(
        "memory.remember", ctx,
        {"content": "Deploys on Fridays", "memory_type": "preference", "scope": "project"},
    )
    assert result.success is True
    captured = fake_memory.captured
    assert captured["user_id"] == ctx.user_id
    assert captured["memory_type"] is MemoryType.PREFERENCE
    assert captured["project_id"] == ctx.project_id
    assert captured["layer"] is MemoryLayer.L2_PROJECT


@pytest.mark.anyio
async def test_memory_remember_requires_user(fake_memory):
    result = await _registry().execute(
        "memory.remember", _ctx(user_id=None), {"content": "hello"},
    )
    assert result.success is False
    assert fake_memory.captured == {}


@pytest.mark.anyio
async def test_memory_remember_project_scope_without_project_fails(fake_memory):
    result = await _registry().execute(
        "memory.remember", _ctx(project_id=None),
        {"content": "hello", "scope": "project"},
    )
    assert result.success is False
    assert fake_memory.captured == {}


@pytest.mark.anyio
async def test_memory_remember_service_error_becomes_failed_result(fake_memory):
    fake_memory.error = ValueError("Không thể tạo embedding cho nội dung bộ nhớ")
    result = await _registry().execute(
        "memory.remember", _ctx(), {"content": "hello"},
    )
    assert result.success is False
    assert "embedding" in result.content


@pytest.mark.anyio
async def test_memory_remember_llm_error_propagates(fake_memory):
    fake_memory.error = LLMError("provider_error", "LLM down")
    with pytest.raises(LLMError):
        await smt.memory_remember_handler(
            _ctx(), smt.MemoryRememberArgs(content="hello")
        )


@pytest.mark.anyio
async def test_memory_remember_invalid_memory_type_rejected_by_registry(fake_memory):
    result = await _registry().execute(
        "memory.remember", _ctx(),
        {"content": "hello", "memory_type": "secret"},
    )
    assert result.success is False
    assert fake_memory.captured == {}


# --------------------------------------------------------------------------- todo.write

@pytest.mark.anyio
async def test_todo_write_replaces_list_in_tracker():
    tracker = FacetTracker(["facet one"])
    ctx = _ctx(facet_tracker=tracker)
    registry = _registry()

    first = await registry.execute("todo.write", ctx, {"items": [
        {"content": "Research sources", "status": "in_progress"},
        {"content": "Draft answer", "status": "pending"},
    ]})
    assert first.success is True
    assert tracker.todos == [
        {"content": "Research sources", "status": "in_progress"},
        {"content": "Draft answer", "status": "pending"},
    ]
    assert "Research sources" in first.content

    second = await registry.execute("todo.write", ctx, {"items": [
        {"content": "Only remaining step", "status": "pending"},
    ]})
    assert second.success is True
    assert tracker.todos == [{"content": "Only remaining step", "status": "pending"}]
    assert second.metadata["stored_in"] == "facet_tracker"


@pytest.mark.anyio
async def test_todo_write_without_tracker_uses_extras():
    ctx = _ctx(facet_tracker=None)
    result = await _registry().execute("todo.write", ctx, {"items": [
        {"content": "Step one"},
    ]})
    assert result.success is True
    assert ctx.extras["todos"] == [{"content": "Step one", "status": "pending"}]
    assert result.metadata["stored_in"] == "ctx.extras"


@pytest.mark.anyio
async def test_todo_write_over_20_items_fails():
    ctx = _ctx(facet_tracker=FacetTracker())
    result = await _registry().execute("todo.write", ctx, {"items": [
        {"content": f"step {i}", "status": "pending"} for i in range(21)
    ]})
    assert result.success is False
    assert ctx.facet_tracker.todos == []


def test_facet_tracker_todos_state_round_trip_and_legacy():
    tracker = FacetTracker(["a", "b"], todos=[
        {"content": "one", "status": "completed"},
        {"content": "two", "status": "in_progress"},
    ])
    state = tracker.to_state()
    assert state["todos"] == [
        {"content": "one", "status": "completed"},
        {"content": "two", "status": "in_progress"},
    ]
    restored = FacetTracker.from_state(state)
    assert restored.todos == tracker.todos
    assert restored.facet_texts() == ["a", "b"]
    assert restored.coverage == tracker.coverage

    legacy = FacetTracker.from_state({"facets": [{"text": "old", "index": 0}], "coverage": 0.0})
    assert legacy.todos == []
    assert legacy.facet_texts() == ["old"]

    tracker.set_todos([{"content": "replaced", "status": "bogus"}])
    assert tracker.todos == [{"content": "replaced", "status": "pending"}]
