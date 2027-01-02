"""Lát J2/J3: a real Plan mode (registry + review gate) and ask_user pause.

Covers the two behaviours that make "mode" more than a label:

- ``ModeRegistry`` really registers ``plan`` with a plan-gated loop strategy
  and a ``plan_review`` approval gate, and the run freezes a snapshot that
  carries enough data (``tools_used``, ``fallback_route``) to steer the run;
- a plan-gated turn *presents* the plan document (persisted on the session,
  no broker wait) and ends; chat feedback revises it across later turns and
  only an explicit approval starts execution;
- ``ask.user`` is a model-callable tool that pauses the same way and hands
  the user's answer back to the model, mounted only when the interaction
  feature flag is on;
- the interaction broker settles the first answer once, survives an answer
  arriving in another process (Redis), and the answer endpoint rejects a
  foreign / duplicate / unknown answer.
"""

from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace

import pytest

from app.api.controllers.chat import answer_chat_interaction, router as chat_router
from app.config.settings import settings
from app.services.agent.modes.contract import (
    AgentMode,
    BudgetProfile,
    LoopStrategy,
    ModeDefinition,
    ModeSnapshot,
)
from app.services.agent.modes.plan import (
    build_plan_document,
    fold_plan_events,
    reconcile_plan_state,
    resolve_plan_facets,
)
from app.services.agent.modes.registry import (
    ModeRegistry,
    build_default_mode_registry,
)
from app.services.agent.modes.router import ModeRouter
from app.services.agent.runtime.cancellation import (
    CancellationController,
    CancellationReason,
)
from app.services.agent.runtime.interaction import (
    InteractionAnswer,
    InteractionBroker,
    InteractionKind,
    InteractionRequest,
    get_interaction_broker,
)
from app.services.agent.runtime.loop import AgentLoopRunner
from app.services.agent.runtime.state import AgentRunState, RunIdentity
from app.services.agent.runtime.stream_bus import StreamBus
from app.services.agent.tools.catalog import build_default_registry
from app.services.agent.tools.catalog.ask_user import AskUserArgs, register_ask_user_tools
from app.services.agent.tools.contract import ToolContext, ToolResult
from app.services.agent.tools.mount import (
    ToolMountFlags,
    compose_enabled_tools,
    model_visible_tools,
)


class _MockRedis:
    """Minimal Redis stand-in (get/set/setex) honouring ``nx``."""

    def __init__(self) -> None:
        self.store: dict[str, str] = {}

    def get(self, key):
        return self.store.get(key)

    def set(self, key, value, ex=None, nx=False):
        if nx and key in self.store:
            return None
        self.store[key] = value
        return True

    def setex(self, key, ttl, value):
        self.store[key] = value
        return True


# --------------------------------------------------------------------------
# Mode registry / snapshot
# --------------------------------------------------------------------------


def test_default_registry_registers_plan():
    registry = build_default_mode_registry()
    assert "plan" in registry
    definition = registry.get("plan")
    assert definition.id is AgentMode.PLAN
    assert definition.loop_strategy is LoopStrategy.PLAN_GATED_LOOP
    assert definition.approval_gates == ("plan_review",)
    assert "sandbox.exec" in definition.tools_used


def test_plan_is_not_registered_when_disabled_by_env(monkeypatch):
    monkeypatch.setattr(settings, "AGENT_MODES_ENABLED", ["normal"], raising=False)
    registry = build_default_mode_registry(["normal"])
    assert "plan" not in registry
    # Lookup still fails closed to NORMAL, never to plan.
    assert registry.get("plan").id is AgentMode.NORMAL
    router = ModeRouter(registry=registry)
    assert router.resolve_requested("plan") is None


def test_mode_snapshot_carries_dispatch_data():
    definition = ModeDefinition(
        id=AgentMode.PLAN,
        display_name="Plan",
        description="x",
        stages=("planner", "plan_gate"),
        tools_used=("retrieval.query", "sandbox.exec"),
        loop_strategy=LoopStrategy.PLAN_GATED_LOOP,
        budget_profile=BudgetProfile(max_turns=3),
        approval_gates=("plan_review",),
        fallback_route="normal",
    )
    snapshot = ModeSnapshot.from_definition(definition, source="state")
    payload = snapshot.to_dict()
    assert payload["tools_used"] == ["retrieval.query", "sandbox.exec"]
    assert payload["fallback_route"] == "normal"
    assert payload["budget_profile"]["max_turns"] == 3
    assert payload["approval_gates"] == ["plan_review"]


def test_plan_resolves_from_router():
    snapshot = ModeRouter().resolve_for_state({"agent_mode": "plan"})
    assert snapshot.mode_id == "plan"
    assert snapshot.loop_strategy == LoopStrategy.PLAN_GATED_LOOP.value
    assert snapshot.approval_gates == ("plan_review",)


# --------------------------------------------------------------------------
# Plan document (pure renderer)
# --------------------------------------------------------------------------


def test_build_plan_document_renders_facets_and_steps():
    state = {"directive": "So sánh SSE và WebSocket", "facets": ["SSE", "WebSocket"]}
    document = build_plan_document(state, language="vi")
    assert "Kế hoạch thực thi" in document
    assert "SSE" in document and "WebSocket" in document
    assert "Truy xuất" in document and "Soạn câu trả lời" in document


def test_build_plan_document_uses_tracker_snapshot_when_plain_facets_absent():
    state = {
        "facet_tracker_state": {"facets": [{"text": "Chi phí vận hành"}]},
    }
    document = build_plan_document(state, language="en")
    assert "Chi phí vận hành" in document
    assert "Execution plan" in document


def test_build_plan_document_handles_a_question_without_facets():
    document = build_plan_document({"directive": "Xin chào"}, language="vi")
    assert "không tách được" in document


# --------------------------------------------------------------------------
# Interaction broker
# --------------------------------------------------------------------------


def _broker() -> InteractionBroker:
    return InteractionBroker()


def _request(broker: InteractionBroker, **kwargs) -> InteractionRequest:
    kwargs.setdefault("kind", InteractionKind.QUESTION)
    kwargs.setdefault("run_id", "run-1")
    kwargs.setdefault("session_id", "sess-1")
    kwargs.setdefault("user_id", "user-1")
    kwargs.setdefault("question", "Which one?")
    return broker.create(**kwargs)


def test_broker_returns_request_by_id():
    broker = _broker()
    request = _request(broker)
    assert broker.get(request.id) == request
    assert broker.get("nope") is None


@pytest.mark.anyio
async def test_broker_wakes_a_same_process_waiter_immediately():
    broker = _broker()
    request = _request(broker)
    waiter = asyncio.create_task(broker.wait(request, 5.0))
    await asyncio.sleep(0.05)
    assert broker.answer(request.id, InteractionAnswer(answer="Option A"))

    answer = await asyncio.wait_for(waiter, timeout=1.0)
    assert answer is not None and answer.answer == "Option A"
    broker.release(request.id)


@pytest.mark.anyio
async def test_broker_first_answer_wins():
    broker = _broker()
    request = _request(broker)
    assert broker.answer(request.id, InteractionAnswer(answer="first")) is True
    assert broker.answer(request.id, InteractionAnswer(answer="second")) is False
    assert (await broker.wait(request, 0.05)).answer == "first"


@pytest.mark.anyio
async def test_broker_wait_times_out_without_an_answer():
    broker = _broker()
    request = _request(broker)
    assert await broker.wait(request, 0.05) is None


@pytest.mark.anyio
async def test_broker_wait_stops_when_the_turn_is_cancelled():
    broker = _broker()
    request = _request(broker)
    cancelled = {"value": False}

    def probe() -> bool:
        return cancelled["value"]

    waiter = asyncio.create_task(broker.wait(request, 30.0, probe))
    await asyncio.sleep(0.05)
    cancelled["value"] = True
    assert await asyncio.wait_for(waiter, timeout=1.0) is None


@pytest.mark.anyio
async def test_broker_picks_up_an_answer_written_by_another_worker(monkeypatch):
    broker = _broker()
    request = _request(broker)
    mock_redis = _MockRedis()
    monkeypatch.setattr(
        "app.services.core.redis_service.redis_cache_service.redis", mock_redis
    )
    # No in-process waiter here: the "other worker" answer only exists in
    # Redis, which the waiting side polls.
    waiter = asyncio.create_task(broker.wait(request, 5.0))
    await asyncio.sleep(0.05)
    mock_redis.store["ragflash:interaction:%s:answer" % request.id] = (
        '{"answer": "from another worker", "decision": null, '
        '"answered_by": "user-9", "answered_at": 0.0}'
    )
    answer = await asyncio.wait_for(waiter, timeout=1.0)
    assert answer is not None and answer.answer == "from another worker"


@pytest.mark.anyio
async def test_broker_answer_rejects_duplicate_in_another_worker(monkeypatch):
    broker = _broker()
    request = _request(broker)
    mock_redis = _MockRedis()
    monkeypatch.setattr(
        "app.services.core.redis_service.redis_cache_service.redis", mock_redis
    )
    # First answer writes the Redis key (nx).
    assert broker.answer(request.id, InteractionAnswer(answer="one")) is True
    # A second submit cannot overwrite it.
    assert broker.answer(request.id, InteractionAnswer(answer="two")) is False


# --------------------------------------------------------------------------
# Plan review gate through the real loop
# --------------------------------------------------------------------------


class _PlanGateHost:
    """Minimal host: the planner seeds the facets, nothing else runs.

    ``planner`` marks the run complete so that, once the plan is approved,
    the search loop exits immediately and the turn stops at synthesis - the
    test observes the gate, not the retrieval engine.
    """

    def __init__(self, facets: list[str] | None = None) -> None:
        self.facets = facets if facets is not None else ["SSE", "WebSocket"]
        self.calls: dict[str, int] = {}

    def _count(self, name: str) -> int:
        self.calls[name] = self.calls.get(name, 0) + 1
        return self.calls[name]

    async def planner(self, state, config=None):
        self._count("planner")
        return {"facets": list(self.facets), "is_complete": True, "stop_reason": "completed"}

    async def reasoner(self, state, config=None):
        self._count("reasoner")
        return {"messages": []}

    async def executor(self, state, config=None):
        self._count("executor")
        return {}

    async def execution_validator(self, state, config=None):
        self._count("execution_validator")
        return {}

    async def observer(self, state, config=None):
        self._count("observer")
        return {"is_complete": True}

    async def finalizer(self, state, config=None):
        self._count("finalizer")
        return {"final_answer": "synthesised"}

    async def citation_validator(self, state, config=None):
        self._count("citation_validator")
        return {"unverified_claims": None, "validated_evidence": []}

    async def memory_extractor(self, state, config=None):
        self._count("memory_extractor")
        return {}


def _plan_run_state(host: _PlanGateHost, *, language: str = "vi") -> AgentRunState:
    run_id = uuid.uuid4()
    identity = RunIdentity(
        run_id=run_id,
        task_id=run_id,
        session_id=uuid.uuid4(),
        user_id=uuid.uuid4(),
        project_id=uuid.uuid4(),
        response_language=language,
        directive="So sánh SSE và WebSocket",
    )
    values = {
        "task_id": str(run_id),
        "user_id": str(identity.user_id),
        "project_id": str(identity.project_id),
        "directive": identity.directive,
        "messages": [],
        "conversation_history": [],
        "current_turn": 0,
        "max_turns": 6,
        "is_complete": False,
        "total_tokens": 0,
    }
    run_state = AgentRunState.from_initial_values(identity, values)
    # Freeze the snapshot exactly like a plan-mode turn would.
    run_state.mode_snapshot = ModeSnapshot(
        mode_id="plan",
        loop_strategy=LoopStrategy.PLAN_GATED_LOOP.value,
        stages=("planner", "plan_gate"),
        approval_gates=("plan_review",),
    )
    run_state.values["mode_snapshot"] = run_state.mode_snapshot.to_dict()
    run_state.values["agent_mode"] = "plan"
    return run_state


async def _run_plan_presentation_turn(
    monkeypatch,
    host: _PlanGateHost,
    *,
    existing_doc: dict | None = None,
    directive: str = "So sánh SSE và WebSocket",
    title_outcome: str = "fake",
):
    monkeypatch.setattr(settings, "AGENT_TOOLS_ENABLED", False, raising=False)
    captured: dict = {}
    title_calls = {"count": 0}
    captured["title_calls"] = title_calls

    async def fake_run_db_task(fn, *args, **kwargs):
        captured["args"] = args
        return None

    async def fake_generate_plan_base_title(goal, facets, language, config):
        title_calls["count"] += 1
        if title_outcome == "raise":
            raise RuntimeError("llm unavailable")
        return "Kế hoạch SSE và WebSocket", {
            "caller": "agent.plan_title",
            "requested_provider": "fake",
            "requested_model": "fake-model",
            "duration_ms": 3,
        }

    import app.services.agent.runtime.loop as loop_module

    monkeypatch.setattr(loop_module, "run_db_task", fake_run_db_task)
    monkeypatch.setattr(loop_module, "generate_plan_base_title", fake_generate_plan_base_title)
    run_state = _plan_run_state(host)
    run_state.values["directive"] = directive
    run_state.values["plan_active"] = True
    run_state.values["plan_doc_existing"] = existing_doc
    bus = StreamBus(run_id=str(run_state.identity.run_id))
    runner = AgentLoopRunner(host=host, bus=bus)
    result = await asyncio.wait_for(runner.run(run_state, {"configurable": {}}), timeout=10.0)
    events = [event async for event in bus.subscribe(from_seq=0)]
    return result, events, captured


@pytest.mark.anyio
async def test_plan_presentation_persists_draft_and_ends_turn(monkeypatch):
    host = _PlanGateHost()
    result, events, captured = await _run_plan_presentation_turn(monkeypatch, host)

    assert result.values.get("plan_presented") is True
    assert "finalizer" not in host.calls
    assert "reasoner" not in host.calls
    assert not [e for e in events if e.type == "plan.review"]
    assert "SSE" in result.values["final_answer"]
    doc = captured["args"][1]
    assert doc["status"] == "draft"
    assert doc["revision"] == 1
    assert captured["title_calls"]["count"] == 1
    assert doc["title"] == "Kế hoạch SSE và WebSocket"
    assert doc["title_base"] == "Kế hoạch SSE và WebSocket"
    assert doc["filename"] == "ke-hoach-sse-va-websocket.md"
    assert "Kế hoạch SSE và WebSocket" in doc["content"]
    assert "SSE" in doc["content"] and "WebSocket" in doc["content"]
    assert doc["filename"] in result.values["final_answer"]
    assert "khung bên phải" not in result.values["final_answer"]
    assert "Truy xuất" in doc["content"] and "Truy xuất" not in result.values["final_answer"]
    assert doc["history"] == []
    assert doc["facets"] == ["SSE", "WebSocket"]
    assert host.calls.get("memory_extractor") == 1
    _event_types = [e.get("event_type") for e in result.values.get("session_events") or []]
    assert "loop.model_request" in _event_types and "loop.round" in _event_types
    assert "plan.presented" in _event_types
    _stage_events = [
        e for e in result.values.get("session_events") or []
        if e.get("event_type") == "loop.stage"
    ]
    assert [e["payload"]["stage"] for e in _stage_events] == ["planner", "plan_title"]
    assert all(e.get("schema_version") == 2 for e in _stage_events)
    _planner_stage = _stage_events[0]["payload"]
    assert _planner_stage["facets"] == 2
    assert _planner_stage["source"] == "seeded"
    assert _planner_stage["duration_ms"] >= 0
    _title_stage = _stage_events[1]["payload"]
    assert _title_stage["source"] == "llm"
    assert _title_stage["duration_ms"] == 3


@pytest.mark.anyio
async def test_plan_presentation_revision_increments_and_keeps_goal(monkeypatch):
    _first, _events, captured_first = await _run_plan_presentation_turn(
        monkeypatch, _PlanGateHost()
    )
    first_doc = captured_first["args"][1]

    host = _PlanGateHost()
    result, _events2, captured = await _run_plan_presentation_turn(
        monkeypatch,
        host,
        existing_doc=first_doc,
        directive="Bỏ WebSocket, chỉ tập trung SSE",
    )

    doc = captured["args"][1]
    assert doc["revision"] == 2
    assert doc["goal"] == first_doc["goal"] == "So sánh SSE và WebSocket"
    assert captured["title_calls"]["count"] == 0
    assert doc["title"] == "Kế hoạch SSE và WebSocket v2"
    assert doc["filename"] == "ke-hoach-sse-va-websocket-v2.md"
    assert result.values.get("plan_presented") is True
    assert len(doc["history"]) == 1
    assert doc["history"][0]["revision"] == 1
    assert doc["history"][0]["title"] == first_doc["title"]
    assert doc["history"][0]["filename"] == first_doc["filename"]
    _event_types = [e.get("event_type") for e in result.values.get("session_events") or []]
    assert "plan.presented" in _event_types
    assert "loop.model_request" not in _event_types
    _stage_events = [
        e for e in result.values.get("session_events") or []
        if e.get("event_type") == "loop.stage"
    ]
    assert [e["payload"]["stage"] for e in _stage_events] == ["planner", "plan_title"]
    assert all(e.get("schema_version") == 2 for e in _stage_events)
    assert _stage_events[0]["payload"]["facets"] == 2
    assert _stage_events[0]["payload"]["source"] == "seeded"
    _title_stage = _stage_events[1]["payload"]
    assert _title_stage["source"] == "reused"
    assert "duration_ms" not in _title_stage


@pytest.mark.anyio
async def test_plan_title_falls_back_when_llm_fails(monkeypatch):
    _result, _events, captured = await _run_plan_presentation_turn(
        monkeypatch, _PlanGateHost(), title_outcome="raise"
    )

    doc = captured["args"][1]
    assert doc["title"] == "Kế hoạch So sánh SSE và WebSocket"
    assert doc["filename"] == "ke-hoach-so-sanh-sse-va-websocket.md"
    _event_types = [e.get("event_type") for e in _result.values.get("session_events") or []]
    assert "plan.presented" in _event_types
    assert "loop.model_request" not in _event_types
    _stage_events = [
        e for e in _result.values.get("session_events") or []
        if e.get("event_type") == "loop.stage"
    ]
    assert [e["payload"]["stage"] for e in _stage_events] == ["planner", "plan_title"]
    assert all(e.get("schema_version") == 2 for e in _stage_events)
    assert _stage_events[0]["payload"]["facets"] == 2
    assert _stage_events[0]["payload"]["source"] == "seeded"
    _title_stage = _stage_events[1]["payload"]
    assert _title_stage["source"] == "fallback"
    assert "duration_ms" not in _title_stage


def test_build_session_plan_context_guidance():
    from app.services.agent.modes.plan import build_session_plan_context

    draft = build_session_plan_context({
        "title": "Kế hoạch X", "revision": 2, "status": "draft",
        "goal": "Mục tiêu X", "content": "### Kế hoạch X\n- mục một",
    })
    assert "Kế hoạch X" in draft and "revision 2" in draft
    assert "draft, not yet approved; discuss and evaluate only, do not execute" in draft

    approved = build_session_plan_context({
        "title": "Kế hoạch X", "revision": 2, "status": "approved",
        "goal": "Mục tiêu X", "content": "### Kế hoạch X",
    })
    assert "approved; executing it is allowed" in approved
    assert build_session_plan_context(None) == ""
    assert build_session_plan_context({"content": ""}) == ""


def _pev(seq, event_type, **payload):
    return {"event_type": event_type, "payload": payload, "seq": seq}


def _presented(seq, revision, content="### Kế hoạch X", **extra):
    return _pev(
        seq,
        "plan.presented",
        revision=revision,
        title=f"Kế hoạch X v{revision}" if revision > 1 else "Kế hoạch X",
        title_base="Kế hoạch X",
        filename=f"ke-hoach-x-v{revision}.md" if revision > 1 else "ke-hoach-x.md",
        goal="Mục tiêu X",
        content=content,
        run_id="run-1",
        **extra,
    )


def test_fold_presented_approved_execution_lifecycle():
    folded = fold_plan_events([
        _presented(1, 1),
        _pev(2, "plan.approved", revision=1, title="Kế hoạch X", filename="ke-hoach-x.md", goal="Mục tiêu X", run_id="run-1"),
        _pev(3, "plan.execution_started", revision=1, title="Kế hoạch X", filename="ke-hoach-x.md"),
    ])
    assert folded["doc"]["revision"] == 1
    assert folded["doc"]["status"] == "approved"
    assert folded["doc"]["content"] == "### Kế hoạch X"
    assert folded["active"] is False
    assert folded["pending_execution"] is False


def test_fold_presented_sets_draft_and_active():
    folded = fold_plan_events([_presented(1, 1, facets=["SSE"])])
    assert folded["doc"]["status"] == "draft"
    assert folded["doc"]["facets"] == ["SSE"]
    assert folded["active"] is True
    assert folded["pending_execution"] is False


def test_fold_mode_changed_toggles_active_only():
    folded = fold_plan_events([
        _presented(1, 1),
        _pev(2, "plan.mode_changed", active=False, revision=1, title="Kế hoạch X"),
    ])
    assert folded["active"] is False
    assert folded["doc"]["status"] == "draft"
    folded = fold_plan_events([
        _pev(1, "plan.mode_changed", active=False, revision=1, title="Kế hoạch X"),
        _pev(2, "plan.mode_changed", active=True, revision=1, title="Kế hoạch X"),
    ])
    assert folded == {"doc": None, "active": True, "pending_execution": False}


def test_fold_skips_contentless_presented():
    folded = fold_plan_events([
        _presented(1, 1, content=""),
        _presented(2, 2),
    ])
    assert folded["doc"]["revision"] == 2
    assert folded["active"] is True
    only_stub = fold_plan_events([_presented(1, 1, content="")])
    assert only_stub == {"doc": None, "active": False, "pending_execution": False}


def test_fold_out_of_order_and_stale_revision_events():
    folded = fold_plan_events([
        _presented(2, 2, content="rev2"),
        _presented(1, 1, content="rev1"),
        _pev(3, "plan.approved", revision=1, title="Kế hoạch X", filename="ke-hoach-x.md", goal="Mục tiêu X", run_id="run-1"),
    ])
    assert folded["doc"]["revision"] == 2
    assert folded["doc"]["content"] == "rev2"
    assert folded["doc"]["status"] == "draft"
    assert folded["pending_execution"] is False
    assert [h["revision"] for h in folded["doc"]["history"]] == [1]


def test_fold_approved_without_doc_builds_stub():
    folded = fold_plan_events([
        _pev(1, "plan.approved", revision=3, title="Kế hoạch X", filename="ke-hoach-x-v3.md", goal="G", run_id="r9"),
    ])
    assert folded["doc"]["status"] == "approved"
    assert folded["doc"]["content"] == ""
    assert folded["pending_execution"] is True
    assert folded["active"] is False


def test_reconcile_journal_ahead_adopts_folded():
    meta = {
        "doc": {"revision": 1, "title": "Kế hoạch X", "content": "old", "status": "draft"},
        "active": True,
        "pending_execution": False,
    }
    result = reconcile_plan_state(meta, [_presented(1, 1, content="old"), _presented(2, 2, content="new")])
    assert result["doc"]["revision"] == 2
    assert result["doc"]["content"] == "new"
    assert result["active"] is True


def test_reconcile_metadata_ahead_keeps_metadata():
    meta_doc = {"revision": 3, "title": "Kế hoạch X", "content": "meta rev3", "status": "draft"}
    meta = {"doc": meta_doc, "active": True, "pending_execution": False}
    result = reconcile_plan_state(meta, [_presented(1, 2, content="journal rev2")])
    assert result["doc"] is meta_doc
    assert result["active"] is True


def test_reconcile_same_revision_applies_journal_flags():
    meta = {
        "doc": {"revision": 1, "title": "Kế hoạch X", "content": "body", "status": "draft"},
        "active": True,
        "pending_execution": False,
    }
    approved = reconcile_plan_state(meta, [
        _presented(1, 1, content="body"),
        _pev(2, "plan.approved", revision=1, title="Kế hoạch X", filename="ke-hoach-x.md", goal="Mục tiêu X", run_id="run-1"),
    ])
    assert approved["doc"]["status"] == "approved"
    assert approved["doc"]["content"] == "body"
    assert approved["active"] is False
    assert approved["pending_execution"] is True

    executed = reconcile_plan_state(meta, [
        _presented(1, 1, content="body"),
        _pev(2, "plan.approved", revision=1, title="Kế hoạch X", filename="ke-hoach-x.md", goal="Mục tiêu X", run_id="run-1"),
        _pev(3, "plan.execution_started", revision=1, title="Kế hoạch X", filename="ke-hoach-x.md"),
    ])
    assert executed["pending_execution"] is False
    assert executed["doc"]["status"] == "approved"


def test_reconcile_same_revision_without_flag_events_keeps_metadata():
    meta = {
        "doc": {"revision": 1, "title": "Kế hoạch X", "content": "body", "status": "approved"},
        "active": False,
        "pending_execution": True,
    }
    result = reconcile_plan_state(meta, [_presented(1, 1, content="body")])
    assert result["doc"]["status"] == "approved"
    assert result["active"] is False
    assert result["pending_execution"] is True


def test_reconcile_contentless_fold_keeps_metadata_doc():
    meta_doc = {"revision": 1, "title": "Kế hoạch X", "content": "meta body", "status": "draft"}
    meta = {"doc": meta_doc, "active": True, "pending_execution": False}
    result = reconcile_plan_state(meta, [_presented(1, 2, content="")])
    assert result["doc"] is meta_doc


def test_reconcile_adopts_folded_when_metadata_missing():
    result = reconcile_plan_state({}, [_presented(1, 1, content="from journal")])
    assert result["doc"]["content"] == "from journal"
    assert result["active"] is True


def test_resolve_plan_facets_falls_back_to_cleaned_existing():
    state = {"facets": ["**Truy xuất** — tra cứu tài liệu"]}
    existing = {"facets": ["SSE", "**Đối chiếu** — kiểm chứng", "WebSocket"]}
    assert resolve_plan_facets(state, existing) == ["SSE", "WebSocket"]
    assert resolve_plan_facets({"facets": ["SSE"]}, existing) == ["SSE"]
    assert resolve_plan_facets({}, None) == []


@pytest.mark.anyio
async def test_plan_revision_falls_back_to_previous_facets(monkeypatch):
    _first, _events, captured_first = await _run_plan_presentation_turn(
        monkeypatch, _PlanGateHost()
    )
    first_doc = captured_first["args"][1]
    assert first_doc["facets"] == ["SSE", "WebSocket"]

    host = _PlanGateHost(
        facets=["**Truy xuất** — tra cứu tài liệu", "**Soạn câu trả lời** — tổng hợp"]
    )
    result, _events2, captured = await _run_plan_presentation_turn(
        monkeypatch,
        host,
        existing_doc=first_doc,
        directive="Bỏ WebSocket, chỉ tập trung SSE",
    )

    doc = captured["args"][1]
    assert doc["revision"] == 2
    assert doc["facets"] == ["SSE", "WebSocket"]
    assert "- SSE" in doc["content"] and "- WebSocket" in doc["content"]
    assert "SSE; WebSocket" in result.values["final_answer"]
    assert host.calls.get("memory_extractor") == 1
    directive = result.values["directive"]
    assert "[Người dùng góp ý sửa kế hoạch: Bỏ WebSocket, chỉ tập trung SSE]" in directive
    assert first_doc["content"] not in directive
    assert "[Bản kế hoạch hiện tại:" not in directive


@pytest.mark.anyio
async def test_normal_mode_never_presents_a_plan(monkeypatch):
    host = _PlanGateHost()
    monkeypatch.setattr(settings, "AGENT_TOOLS_ENABLED", False, raising=False)
    run_state = _plan_run_state(host)
    run_state.mode_snapshot = ModeSnapshot(
        mode_id="normal", loop_strategy=LoopStrategy.AGENT_LOOP.value
    )
    bus = StreamBus(run_id=str(run_state.identity.run_id))
    runner = AgentLoopRunner(host=host, bus=bus)
    result = await asyncio.wait_for(runner.run(run_state, {"configurable": {}}), timeout=10.0)
    events = [event async for event in bus.subscribe(from_seq=0)]
    assert not result.values.get("plan_presented")
    assert not [e for e in events if e.type == "plan.review"]


# --------------------------------------------------------------------------
# ask.user tool
# --------------------------------------------------------------------------


def test_ask_user_is_registered_in_the_default_registry():
    registry = build_default_registry()
    definition = registry.get("ask.user")
    assert definition is not None
    assert definition.mode.value == "model_callable"
    assert definition.read_only is True


def test_ask_user_mount_follows_the_interaction_flag():
    flags = ToolMountFlags(tool_calling_enabled=True, interaction_enabled=True)
    assert "ask.user" in compose_enabled_tools(flags)
    assert "ask.user" in model_visible_tools(flags)

    off = ToolMountFlags(tool_calling_enabled=True, interaction_enabled=False)
    assert "ask.user" not in compose_enabled_tools(off)
    assert "ask.user" not in model_visible_tools(off)


def test_ask_user_can_be_disabled_by_the_user():
    flags = ToolMountFlags(
        tool_calling_enabled=True,
        interaction_enabled=True,
        disabled_tools=frozenset({"ask.user"}),
    )
    assert "ask.user" in compose_enabled_tools(flags)
    assert "ask.user" not in model_visible_tools(flags)


def _tool_ctx(**kwargs) -> ToolContext:
    ctx = ToolContext(
        run_id=uuid.uuid4(),
        session_id=uuid.uuid4(),
        user_id=uuid.uuid4(),
        **kwargs,
    )
    return ctx


@pytest.mark.anyio
async def test_ask_user_returns_the_answer_and_emits_events(monkeypatch):
    monkeypatch.setattr(settings, "AGENT_ASK_USER_TIMEOUT_SECONDS", 5.0, raising=False)
    monkeypatch.setattr(settings, "AGENT_ASK_USER_ENABLED", True, raising=False)
    broker = get_interaction_broker()
    created: list[InteractionRequest] = []
    original_create = broker.create

    def spy_create(**kwargs):
        request = original_create(**kwargs)
        created.append(request)
        return request

    monkeypatch.setattr(broker, "create", spy_create)

    emitted: list[tuple[str, dict]] = []
    ctx = _tool_ctx()
    ctx.extras["emit_event"] = lambda event_type, payload: emitted.append(
        (event_type, payload)
    )

    from app.services.agent.tools.catalog.ask_user import _ask_user_handler

    task = asyncio.create_task(
        _ask_user_handler(
            ctx,
            AskUserArgs(question="Bạn muốn tóm tắt hay so sánh đầy đủ?", options=["Tóm tắt"]),
        )
    )
    for _ in range(200):
        if created:
            break
        await asyncio.sleep(0.01)
    broker.answer(created[0].id, InteractionAnswer(answer="So sánh đầy đủ"))

    result = await asyncio.wait_for(task, timeout=5.0)
    assert isinstance(result, ToolResult)
    assert "So sánh đầy đủ" in str(result.content)
    assert result.metadata["interaction_id"] == created[0].id
    statuses = [payload.get("status") for event_type, payload in emitted]
    assert statuses == ["pending", "answered"]
    assert all(event_type == "agent.question" for event_type, _ in emitted)
    assert emitted[0][1]["options"] == [{"label": "Tóm tắt", "description": ""}]


@pytest.mark.anyio
async def test_ask_user_option_descriptions_reach_the_event(monkeypatch):
    """Harness shape: an option is {label, description}; plain strings from
    the model are coerced to label-only options."""
    from app.services.agent.tools.catalog.ask_user import (
        AskUserArgs as _Args,
        _ask_user_handler,
    )

    monkeypatch.setattr(settings, "AGENT_ASK_USER_TIMEOUT_SECONDS", 0.05, raising=False)
    ctx = _tool_ctx()
    emitted: list[tuple[str, dict]] = []
    ctx.extras["emit_event"] = lambda event_type, payload: emitted.append(
        (event_type, payload)
    )
    result = await _ask_user_handler(
        ctx,
        _Args(
            question="Chọn định dạng?",
            options=[
                {"label": "PDF", "description": "Định dạng chia sẻ"},
                "Bản in",
            ],
        ),
    )
    assert result.metadata["error_type"] == "AnswerTimeout"
    assert emitted[0][1]["options"] == [
        {"label": "PDF", "description": "Định dạng chia sẻ"},
        {"label": "Bản in", "description": ""},
    ]


def test_broker_options_round_trip_objects_and_legacy_strings():
    broker = InteractionBroker()
    request = broker.create(
        kind=InteractionKind.QUESTION,
        run_id="run-1",
        session_id="sess-1",
        user_id="user-1",
        question="Which?",
        options=[{"label": "A", "description": "first"}, "B"],
    )
    restored = InteractionRequest.from_dict(request.to_dict())
    assert restored.options == (
        {"label": "A", "description": "first"},
        {"label": "B", "description": ""},
    )
    legacy = InteractionRequest.from_dict({**request.to_dict(), "options": ["approve", "reject"]})
    assert legacy.options == (
        {"label": "approve", "description": ""},
        {"label": "reject", "description": ""},
    )


@pytest.mark.anyio
async def test_ask_user_batch_questions_reach_the_event_with_expiry(monkeypatch):
    """DeepTutor/harness batch shape: several questions in one pause,
    carried under ``questions`` with an expiry for the client countdown."""
    import time as _time

    from app.services.agent.tools.catalog.ask_user import (
        AskUserArgs as _Args,
        _ask_user_handler,
    )

    monkeypatch.setattr(settings, "AGENT_ASK_USER_TIMEOUT_SECONDS", 0.05, raising=False)
    monkeypatch.setattr("app.services.core.redis_service.redis_cache_service.redis", None)
    ctx = _tool_ctx()
    emitted: list[tuple[str, dict]] = []
    ctx.extras["emit_event"] = lambda event_type, payload: emitted.append(
        (event_type, payload)
    )
    result = await _ask_user_handler(
        ctx,
        _Args(
            questions=[
                {
                    "question": "Phạm vi nào?",
                    "options": [{"label": "Trong nước", "description": "Chỉ VN"}],
                    "context": "Để giới hạn tài liệu tra cứu.",
                },
                {"question": "Độ dài bao nhiêu?", "options": ["Ngắn"]},
            ]
        ),
    )
    assert result.metadata["error_type"] == "AnswerTimeout"
    pending = emitted[0][1]
    assert pending["question"] == "Phạm vi nào?"
    assert [q["question"] for q in pending["questions"]] == [
        "Phạm vi nào?",
        "Độ dài bao nhiêu?",
    ]
    assert [dict(o) for o in pending["questions"][0]["options"]] == [
        {"label": "Trong nước", "description": "Chỉ VN"}
    ]
    assert [dict(o) for o in pending["questions"][1]["options"]] == [
        {"label": "Ngắn", "description": ""}
    ]
    assert pending["expires_at"] > _time.time() - 1


def test_broker_batch_questions_normalize_and_round_trip():
    broker = InteractionBroker()
    request = broker.create(
        kind=InteractionKind.QUESTION,
        run_id="run-1",
        session_id="sess-1",
        user_id="user-1",
        questions=[
            {"question": "Q1?", "options": ["A"], "context": "why"},
            "Q2?",
        ],
        ttl_s=120,
    )
    assert request.question == "Q1?"
    assert [q["question"] for q in request.questions] == ["Q1?", "Q2?"]
    assert request.expires_at > 0
    restored = InteractionRequest.from_dict(request.to_dict())
    assert restored.questions == request.questions
    assert restored.expires_at == request.expires_at


@pytest.mark.anyio
async def test_ask_user_without_an_emit_channel_fails_closed(monkeypatch):
    monkeypatch.setattr(settings, "AGENT_ASK_USER_TIMEOUT_SECONDS", 5.0, raising=False)
    from app.services.agent.tools.catalog.ask_user import _ask_user_handler

    result = await _ask_user_handler(_tool_ctx(), AskUserArgs(question="Which one?"))
    assert result.success is False
    assert result.metadata["error_type"] == "NoInteractionChannel"


@pytest.mark.anyio
async def test_ask_user_times_out_without_an_answer(monkeypatch):
    monkeypatch.setattr(settings, "AGENT_ASK_USER_TIMEOUT_SECONDS", 0.05, raising=False)
    from app.services.agent.tools.catalog.ask_user import _ask_user_handler

    ctx = _tool_ctx()
    ctx.extras["emit_event"] = lambda event_type, payload: None
    result = await _ask_user_handler(ctx, AskUserArgs(question="Which one?"))
    assert result.success is True
    assert result.metadata["error_type"] == "AnswerTimeout"


@pytest.mark.anyio
async def test_ask_user_after_timeout_does_not_reopen_the_panel(monkeypatch):
    monkeypatch.setattr(settings, "AGENT_ASK_USER_TIMEOUT_SECONDS", 0.05, raising=False)
    from app.services.agent.tools.catalog.ask_user import _ask_user_handler

    ctx = _tool_ctx()
    ctx.extras["emit_event"] = lambda event_type, payload: None
    first = await _ask_user_handler(ctx, AskUserArgs(question="Which format?"))
    assert first.metadata["error_type"] == "AnswerTimeout"

    second = await _ask_user_handler(ctx, AskUserArgs(question="Which format?"))
    assert second.metadata["already_asked"] is True
    assert "did not answer" in str(second.content)


@pytest.mark.anyio
async def test_ask_user_aborts_when_the_run_is_cancelled(monkeypatch):
    monkeypatch.setattr(settings, "AGENT_ASK_USER_TIMEOUT_SECONDS", 5.0, raising=False)

    class _Cancelled:
        def is_cancelled(self) -> bool:
            return True

        def throw_if_cancelled(self) -> None:
            raise RuntimeError("cancelled")

    from app.services.agent.tools.contract import ToolError
    from app.services.agent.tools.catalog.ask_user import _ask_user_handler

    ctx = _tool_ctx(cancellation=_Cancelled())
    ctx.extras["emit_event"] = lambda event_type, payload: None
    with pytest.raises(ToolError):
        await _ask_user_handler(ctx, AskUserArgs(question="Which one?"))


@pytest.mark.anyio
async def test_ask_user_duplicate_question_returns_previous_answer(monkeypatch):
    """Live bug: gpt-4o-mini re-asked the same question every turn.

    The second identical call must hand the earlier answer back instead of
    opening a new interaction (which traps the user in an answer loop).
    """
    monkeypatch.setattr(settings, "AGENT_ASK_USER_TIMEOUT_SECONDS", 5.0, raising=False)
    broker = get_interaction_broker()
    created: list[InteractionRequest] = []
    original_create = broker.create

    def spy_create(**kwargs):
        request = original_create(**kwargs)
        created.append(request)
        return request

    monkeypatch.setattr(broker, "create", spy_create)

    from app.services.agent.tools.catalog.ask_user import _ask_user_handler

    ctx = _tool_ctx()
    emitted: list[tuple[str, dict]] = []
    ctx.extras["emit_event"] = lambda event_type, payload: emitted.append(
        (event_type, payload)
    )
    args = AskUserArgs(
        question="Bạn muốn tóm tắt ngắn gọn hay so sánh đầy đủ?",
        options=["Tóm tắt ngắn gọn", "So sánh đầy đủ"],
    )

    task = asyncio.create_task(_ask_user_handler(ctx, args))
    for _ in range(200):
        if created:
            break
        await asyncio.sleep(0.01)
    broker.answer(created[0].id, InteractionAnswer(answer="So sánh đầy đủ"))
    first = await asyncio.wait_for(task, timeout=5.0)
    assert "So sánh đầy đủ" in str(first.content)
    assert len(created) == 1

    # Same question again (even reworded in case/whitespace): no new panel.
    again = AskUserArgs(
        question="  bạn muốn TÓM TẮT ngắn gọn hay so   sánh đầy đủ? ",
        options=["Tóm tắt ngắn gọn", "So sánh đầy đủ"],
    )
    second = await _ask_user_handler(ctx, again)
    assert second.success is True
    assert second.metadata["duplicate_question"] is True
    assert "So sánh đầy đủ" in str(second.content)
    assert len(created) == 1, "duplicate question must not open a new interaction"
    pending_emits = [p for _, p in emitted if p.get("status") == "pending"]
    assert len(pending_emits) == 1


@pytest.mark.anyio
async def test_ask_user_second_question_in_same_run_returns_first_answer(monkeypatch):
    """One question per run, even reworded (seen live: the model re-asked
    with different wording after the answer and looped)."""
    monkeypatch.setattr(settings, "AGENT_ASK_USER_TIMEOUT_SECONDS", 5.0, raising=False)
    broker = get_interaction_broker()
    created: list[InteractionRequest] = []
    original_create = broker.create

    def spy_create(**kwargs):
        request = original_create(**kwargs)
        created.append(request)
        return request

    monkeypatch.setattr(broker, "create", spy_create)

    from app.services.agent.tools.catalog.ask_user import _ask_user_handler

    ctx = _tool_ctx()
    ctx.extras["emit_event"] = lambda event_type, payload: None

    task = asyncio.create_task(
        _ask_user_handler(ctx, AskUserArgs(question="Bạn muốn phạm vi nào?"))
    )
    for _ in range(200):
        if created:
            break
        await asyncio.sleep(0.01)
    broker.answer(created[-1].id, InteractionAnswer(answer="Trong nước"))
    first = await asyncio.wait_for(task, timeout=5.0)
    assert "Trong nước" in str(first.content)

    second = await _ask_user_handler(
        ctx, AskUserArgs(question="Bạn muốn độ dài bao nhiêu?")
    )
    assert second.success is True
    assert second.metadata["already_asked"] is True
    assert second.metadata["duplicate_question"] is False
    assert "Trong nước" in str(second.content)
    assert len(created) == 1, "second ask must not open a new interaction"


def test_broker_duplicate_question_registry_is_normalized():
    broker = InteractionBroker()
    assert broker.find_answered_question("run-1", "Which format?") is None
    broker.record_answered_question("run-1", "Which format?", "PDF")
    assert broker.find_answered_question("run-1", "  which   FORMAT? ") == "PDF"
    assert broker.find_answered_question("run-2", "Which format?") is None
    assert broker.find_answered_question("run-1", "Which language?") is None


def test_ask_user_tool_is_mounted_by_mode_independent_of_catalog_flags():
    """Mount is a pure function of flags, so the tool never leaks into a
    run that cannot answer a question."""
    registry = build_default_registry()
    register_ask_user_tools(registry.register)
    definition = registry.get("ask.user")
    assert definition is not None
    assert definition.wire_name == "ask_user"


@pytest.mark.anyio
async def test_ask_user_reaches_the_bus_from_a_tool_calling_turn(monkeypatch):
    """End-to-end wiring: the host's emit hook must reach the tool through
    the tool-calling turn, so the model's question becomes a public SSE
    event the client can render as a takeover panel."""
    from types import SimpleNamespace as NS

    from app.services.agent.tools.tool_calling import run_tool_calling_turn

    monkeypatch.setattr(settings, "AGENT_ASK_USER_ENABLED", True, raising=False)
    monkeypatch.setattr(settings, "AGENT_ASK_USER_TIMEOUT_SECONDS", 5.0, raising=False)
    monkeypatch.setattr("app.services.core.redis_service.redis_cache_service.redis", None)

    broker = get_interaction_broker()
    created: list[InteractionRequest] = []
    original_create = broker.create

    def spy_create(**kwargs):
        request = original_create(**kwargs)
        created.append(request)
        return request

    monkeypatch.setattr(broker, "create", spy_create)

    emitted: list[tuple[str, dict]] = []
    gateway = _AskUserGateway()

    async def answer_when_asked() -> None:
        for _ in range(400):
            if created:
                break
            await asyncio.sleep(0.01)
        if created:
            broker.answer(created[0].id, InteractionAnswer(answer="Tóm tắt ngắn gọn"))

    update = await asyncio.wait_for(
        _gather_turn(
            run_tool_calling_turn(
                _tc_state(),
                {"configurable": {}},
                registry=build_default_registry(),
                gateway_resolver=lambda cfg, caller: (
                    gateway,
                    NS(provider="fake", model="fake"),
                ),
                emit=lambda event_type, payload: emitted.append((event_type, payload)),
            ),
            answer_when_asked(),
        ),
        timeout=10.0,
    )
    contents = [str(item.get("content", "")) for item in update["_tool_results"]]
    assert any("Tóm tắt ngắn gọn" in c for c in contents), contents
    statuses = [payload.get("status") for event_type, payload in emitted]
    assert statuses == ["pending", "answered"]
    assert all(event_type == "agent.question" for event_type, _ in emitted)


async def _gather_turn(*coros):
    results = await asyncio.gather(*coros)
    return results[0]


class _AskUserGateway:
    """Fake gateway whose only native call is ``ask.user``."""

    async def stream(self, prepared, messages):
        from types import SimpleNamespace as _NS

        yield _NS(
            delta_text="",
            tool_calls=(
                {
                    "index": 0,
                    "id": "call-ask-1",
                    "name": "ask_user",
                    "arguments": '{"question": "Bạn muốn tóm tắt hay so sánh đầy đủ?", '
                    '"options": ["Tóm tắt", "So sánh đầy đủ"]}',
                },
            ),
        )


def _tc_state():
    from langchain_core.messages import SystemMessage

    return {
        "messages": [SystemMessage(content="sys")],
        "directive": "So sánh giúp tôi",
        "project_id": str(uuid.uuid4()),
        "user_id": str(uuid.uuid4()),
        "task_id": str(uuid.uuid4()),
        "current_turn": 0,
        "turns": [],
        "selected_evidence": [],
        "history_evidence": [],
    }


# --------------------------------------------------------------------------
# Answer endpoint
# --------------------------------------------------------------------------


@pytest.mark.anyio
async def test_answer_endpoint_settles_a_pending_interaction():
    broker = get_interaction_broker()
    owner = uuid.UUID("00000000-0000-0000-0000-000000000042")
    request = _request(broker, user_id=str(owner))
    result = await answer_chat_interaction(
        request.id,
        SimpleNamespace(answer="chạy đi", decision=None),
        SimpleNamespace(id=owner),
    )
    assert result["status"] == "answered"
    assert (await broker.wait(request, 0.05)).answer == "chạy đi"


@pytest.mark.anyio
async def test_answer_endpoint_rejects_a_second_answer():
    broker = get_interaction_broker()
    owner = uuid.UUID("00000000-0000-0000-0000-000000000042")
    request = _request(broker, user_id=str(owner))
    user = SimpleNamespace(id=owner)
    await answer_chat_interaction(request.id, SimpleNamespace(answer="a", decision=None), user)
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as excinfo:
        await answer_chat_interaction(
            request.id, SimpleNamespace(answer="b", decision=None), user
        )
    assert excinfo.value.status_code == 409


@pytest.mark.anyio
async def test_answer_endpoint_rejects_an_unknown_interaction():
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as excinfo:
        await answer_chat_interaction(
            "does-not-exist",
            SimpleNamespace(answer="a", decision=None),
            SimpleNamespace(id=uuid.uuid4()),
        )
    assert excinfo.value.status_code == 404


@pytest.mark.anyio
async def test_answer_endpoint_rejects_another_users_interaction():
    broker = get_interaction_broker()
    request = _request(broker, user_id=str(uuid.UUID("00000000-0000-0000-0000-000000000042")))
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as excinfo:
        await answer_chat_interaction(
            request.id,
            SimpleNamespace(answer="a", decision=None),
            SimpleNamespace(id=uuid.uuid4()),
        )
    assert excinfo.value.status_code == 403


def test_answer_endpoint_is_routed_under_chat():
    routes = {
        (route.path, frozenset(route.methods or ())) for route in chat_router.routes
    }
    assert (
        "/chat/interactions/{interaction_id}/answer",
        frozenset({"POST"}),
    ) in routes


# --------------------------------------------------------------------------
# Total-deadline pause
# --------------------------------------------------------------------------


@pytest.mark.anyio
async def test_total_deadline_survives_a_user_pause():
    controller = CancellationController(
        run_id=uuid.uuid4(), total_timeout_s=0.2
    )
    await controller.start()
    try:
        controller.pause_deadline()
        await asyncio.sleep(0.4)
        assert controller.is_cancelled is False
        controller.resume_deadline()
        await asyncio.sleep(0.35)
        assert controller.is_cancelled is True
        assert controller.reason is CancellationReason.TOTAL_TIMEOUT
    finally:
        await controller.aclose()


@pytest.mark.anyio
async def test_user_stop_still_cancels_during_a_pause():
    controller = CancellationController(
        run_id=uuid.uuid4(), total_timeout_s=30.0
    )
    await controller.start()
    try:
        controller.pause_deadline()
        controller.cancel(CancellationReason.USER_CANCELLED)
        assert controller.is_cancelled is True
        controller.resume_deadline()
        assert controller.reason is CancellationReason.USER_CANCELLED
    finally:
        await controller.aclose()