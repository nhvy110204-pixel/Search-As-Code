"""Phase A: session-event projector, shadow-compare, cutover, backfill.

Covers docs/normal-free-loop-pattern.md §6 phase A: the event-log
projector must reproduce the legacy ``project_tool_history`` output for
the same conversation, the comparison helper must classify each kind of
drift, the free loop must shadow-compare without changing its messages
(off by cutover flag), cut over only when enabled (with legacy
fallback), and the backfill script must be idempotent + dry-runnable.
"""
from __future__ import annotations

import importlib.util
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from app.config.settings import settings as app_settings
from app.observability.metrics import SESSION_EVENT_PROJECTOR_SHADOW_TOTAL
from app.services.agent.tools.tool_calling import project_tool_history
from app.services.chat.event_projector import (
    compare_projected_messages,
    project_messages_from_events,
)
from app.shared.enums import MessageRole, MessageStatus


def _ev(seq, event_type, **payload):
    return {"event_type": event_type, "payload": payload, "seq": seq}


def _shadow_count(result: str) -> float:
    return SESSION_EVENT_PROJECTOR_SHADOW_TOTAL.labels(result=result)._value.get()


# --------------------------------------------------------------- projector

_TOOL_RECORD = {
    "call_id": "call-1",
    "name": "retrieval.query",
    "args": {"query": "nghỉ phép"},
    "result_summary": "hit-result",
    "status": "completed",
}

_ANCHOR_RECORD = {
    "call_id": "call-9",
    "name": "retrieval.query",
    "args": {"query": "nghỉ phép"},
    "result_summary": "hit-anchor",
    "status": "completed",
}

_HISTORY = [
    {"role": "user", "content": "Q1"},
    {"role": "assistant", "content": "A1"},
    {"role": "user", "content": "Q2"},
    {"role": "assistant", "content": "A2", "tool_records": [_TOOL_RECORD]},
    {"role": "user", "content": "Q3"},
    {
        "role": "assistant",
        "content": "Đáp án dở dang",
        "_interrupted": True,
        "tool_records": [_ANCHOR_RECORD],
    },
]

_EVENTS = [
    _ev(1, "turn.started", user_message_id="u1"),
    _ev(2, "message.user", message_id="u1", content="Q1"),
    _ev(3, "message.assistant", message_id="a1", content="A1"),
    _ev(4, "turn.finished", status="completed"),
    _ev(5, "message.user", message_id="u2", content="Q2"),
    _ev(6, "loop.tool_step_frozen", mounted=["retrieval_query"]),
    _ev(7, "tool.call", call_id="call-1", name="retrieval.query", args={"query": "nghỉ phép"}),
    _ev(8, "tool.result", call_id="call-1", name="retrieval.query", status="completed", result_summary="hit-result"),
    _ev(9, "message.assistant", message_id="a2", content="A2"),
    _ev(10, "turn.finished", status="completed"),
    _ev(11, "message.user", message_id="u3", content="Q3"),
    _ev(12, "tool.call", call_id="call-9", name="retrieval.query", args={"query": "nghỉ phép"}),
    _ev(13, "tool.result", call_id="call-9", name="retrieval.query", status="completed", result_summary="hit-anchor"),
    _ev(14, "message.assistant", message_id="a3", content="Đáp án dở dang"),
    _ev(15, "turn.finished", status="failed"),
]


def test_projector_from_events_matches_legacy_projector():
    from test_chat_free_loop import _make_registry

    registry, _ = _make_registry()
    legacy = project_tool_history(_HISTORY, registry=registry, native_supported=True)
    # Events deliberately handed over out of order: seq sorting applies.
    projected = project_messages_from_events(
        list(reversed(_EVENTS)), registry=registry, native_supported=True
    )

    kinds = [type(m).__name__ for m in projected]
    assert kinds == [
        "HumanMessage", "AIMessage",
        "HumanMessage", "AIMessage", "ToolMessage",
        "HumanMessage", "AIMessage", "ToolMessage",
    ]
    comparison = compare_projected_messages(legacy, projected)
    assert comparison["matched"] is True, comparison
    assert comparison["old_length"] == comparison["new_length"] == 8

    assistants = [m for m in projected if isinstance(m, AIMessage)]
    assert assistants[1].tool_calls == [
        {"name": "retrieval_query", "args": {"query": "nghỉ phép"}, "id": "call-1", "type": "tool_call"}
    ]
    tools = [m for m in projected if isinstance(m, ToolMessage)]
    assert [(t.tool_call_id, t.content) for t in tools] == [
        ("call-1", "hit-result"),
        ("call-9", "hit-anchor"),
    ]


def test_projector_non_native_drops_tool_pairs_like_legacy():
    projected = project_messages_from_events(_EVENTS, native_supported=False)
    assert not any(isinstance(m, ToolMessage) for m in projected)
    assert [m.content for m in projected if isinstance(m, AIMessage)] == [
        "A1", "A2", "Đáp án dở dang"
    ]
    assert all(not m.tool_calls for m in projected if isinstance(m, AIMessage))


def test_projector_synthesises_open_tool_calls_like_settlement():
    events = [
        _ev(1, "message.user", message_id="u1", content="Q"),
        _ev(2, "tool.call", call_id="c1", name="retrieval.query", args={"query": "x"}),
        _ev(3, "tool.dispatch", call_id="c1"),
        _ev(4, "tool.call", call_id="c2", name="retrieval.query", args={"query": "y"}),
        _ev(5, "message.assistant", message_id="a1", content="partial"),
    ]
    projected = project_messages_from_events(events)
    tools = [m for m in projected if isinstance(m, ToolMessage)]
    assert [t.content for t in tools] == [
        "TOOL_OUTCOME_UNKNOWN",
        "ABORTED_BEFORE_DISPATCH",
    ]


def test_projector_projects_synthetic_result_events_as_status_content():
    events = [
        _ev(1, "message.user", message_id="u1", content="Q"),
        _ev(2, "tool.call", call_id="c1", name="retrieval.query", args={}),
        _ev(3, "tool.result", call_id="c1", name="retrieval.query", synthetic=True, status="ABORTED_BEFORE_DISPATCH"),
        _ev(4, "message.assistant", message_id="a1", content="partial"),
    ]
    projected = project_messages_from_events(events)
    tools = [m for m in projected if isinstance(m, ToolMessage)]
    assert [t.content for t in tools] == ["ABORTED_BEFORE_DISPATCH"]


def test_projector_branch_ids_order_and_filter():
    # Events arrive in settle order (assistant before its user); branch ids
    # from the preparer dictate the conversation order and membership.
    events = [
        _ev(1, "message.assistant", message_id="a1", parent_message_id="u1", content="A1"),
        _ev(2, "message.user", message_id="u1", parent_message_id=None, content="Q1"),
        _ev(3, "message.assistant", message_id="a9", parent_message_id="u9", content="OTHER-BRANCH"),
        _ev(4, "message.user", message_id="u9", parent_message_id=None, content="OTHER-Q"),
    ]
    projected = project_messages_from_events(events, branch_message_ids=["u1", "a1"])
    assert [(type(m).__name__, m.content) for m in projected] == [
        ("HumanMessage", "Q1"),
        ("AIMessage", "A1"),
    ]


def test_projector_parent_chain_orders_settled_events():
    events = [
        _ev(1, "message.assistant", message_id="a1", parent_message_id="u1", content="A1"),
        _ev(2, "message.user", message_id="u1", parent_message_id=None, content="Q1"),
    ]
    projected = project_messages_from_events(events)
    assert [(type(m).__name__, m.content) for m in projected] == [
        ("HumanMessage", "Q1"),
        ("AIMessage", "A1"),
    ]


def test_projector_places_checkpoint_event_in_relative_position():
    events = [
        _ev(1, "message.user", message_id="u1", content="Q1"),
        _ev(2, "history.checkpoint", content="[compacted earlier conversation]"),
        _ev(3, "message.assistant", message_id="a1", content="A1"),
    ]
    projected = project_messages_from_events(events)
    assert isinstance(projected[1], SystemMessage)
    assert projected[1].content == "[compacted earlier conversation]"


# --------------------------------------------------------------- compare

def test_compare_matched_ignores_whitespace_noise():
    old = [HumanMessage(content="hi   there"), AIMessage(content="ans\n")]
    new = [HumanMessage(content="hi there"), AIMessage(content=" ans ")]
    result = compare_projected_messages(old, new)
    assert result["matched"] is True
    assert result["differences"] == []


def test_compare_classifies_each_difference_kind():
    old = [HumanMessage(content="hi"), AIMessage(content="ans")]

    missing = compare_projected_messages(old, old[:1])
    assert missing["matched"] is False
    assert missing["differences"] == [
        {"index": 1, "kind": "missing_message", "detail": "only in legacy projection role=assistant"}
    ]
    assert missing["old_length"] == 2 and missing["new_length"] == 1

    extra = compare_projected_messages(old, [*old, HumanMessage(content="x")])
    assert extra["differences"][0]["kind"] == "extra_message"
    assert extra["differences"][0]["index"] == 2

    role = compare_projected_messages(old, [AIMessage(content="hi"), AIMessage(content="ans")])
    assert role["differences"][0]["kind"] == "role_mismatch"
    assert "legacy=user" in role["differences"][0]["detail"]

    content = compare_projected_messages(old, [HumanMessage(content="hi"), AIMessage(content="khác hẳn")])
    assert [d["kind"] for d in content["differences"]] == ["content_mismatch"]
    # Detail carries lengths only, never message content.
    assert "khác hẳn" not in content["differences"][0]["detail"]

    old_tool = AIMessage(
        content="ans",
        tool_calls=[{"name": "retrieval_query", "args": {"query": "x"}, "id": "c1", "type": "tool_call"}],
    )
    new_tool = AIMessage(
        content="ans",
        tool_calls=[{"name": "retrieval_query", "args": {"query": "y"}, "id": "c1", "type": "tool_call"}],
    )
    tool = compare_projected_messages([old_tool], [new_tool])
    assert [d["kind"] for d in tool["differences"]] == ["tool_mismatch"]


def test_compare_tail_limit_uses_newest_messages():
    old = [HumanMessage(content=f"m{i}") for i in range(5)]
    new = [HumanMessage(content=f"m{i}") for i in range(5)]
    new[0] = HumanMessage(content="diverged early")
    result = compare_projected_messages(old, new, max_messages=2)
    assert result["matched"] is True
    assert result["old_length"] == result["new_length"] == 2


# --------------------------------------------------------------- outcome coverage

def test_outcome_records_assistant_content_without_model_request(monkeypatch):
    from test_session_events import _outcome_setup

    env = _outcome_setup(monkeypatch)
    env.handler.mark_completed(env.prepared, "Đáp án đầy đủ", 10, 5, 0.0, None, session_events=[])

    assistant_rows = [r for r in env.db.rows if r.event_type == "message.assistant"]
    assert assistant_rows and assistant_rows[0].payload["content"] == "Đáp án đầy đủ"
    assert assistant_rows[0].payload["citations"] == []


def test_outcome_settles_open_tool_call_with_synthetic_result(monkeypatch):
    from test_session_events import _outcome_setup

    env = _outcome_setup(monkeypatch)
    middle = [
        {
            "event_type": "tool.call",
            "payload": {"call_id": "c-open", "name": "retrieval.query", "args": {"query": "x"}},
        }
    ]
    env.handler.mark_cancelled(
        env.prepared, "Đáp án dở dang", 0.0, session_events=middle
    )

    types = [r.event_type for r in env.db.rows]
    result_rows = [r for r in env.db.rows if r.event_type == "tool.result"]
    assert result_rows and result_rows[0].payload["call_id"] == "c-open"
    assert result_rows[0].payload["status"] == "ABORTED_BEFORE_DISPATCH"
    assert types.index("tool.result") < types.index("message.assistant")
    assistant_rows = [r for r in env.db.rows if r.event_type == "message.assistant"]
    assert assistant_rows[0].payload["content"] == "Đáp án dở dang"


# --------------------------------------------------------------- free-loop shadow/cutover

async def _run_turn_with_events(conversation_history, history_events):
    from test_chat_free_loop import (
        _CountingHost, _ScriptedGateway, _make_registry, _native_resolver, _run, _run_state,
    )

    gateway = _ScriptedGateway([{"text": "Đã trả lời."}])
    registry, _ = _make_registry()
    host = _CountingHost(registry, _native_resolver(gateway))
    run_state = _run_state(conversation_history=conversation_history)
    run_state.values["history_events"] = history_events
    await _run(host, run_state)
    first_round = gateway.captured_messages[0]
    return gateway, run_state, first_round


@pytest.mark.anyio
async def test_free_loop_shadow_compare_runs_without_changing_messages(monkeypatch):
    monkeypatch.setattr(app_settings, "HISTORY_EVENT_PROJECTOR_ENABLED", False)
    monkeypatch.setattr(app_settings, "HISTORY_EVENT_PROJECTOR_SHADOW_ENABLED", True)
    history = [
        {"role": "user", "content": "Q1"},
        {"role": "assistant", "content": "A1"},
    ]
    events = [
        _ev(1, "message.user", message_id="u1", content="Q1"),
        _ev(2, "message.assistant", message_id="a1", content="A1"),
    ]
    before = _shadow_count("match")
    gateway, run_state, first_round = await _run_turn_with_events(history, events)

    assert _shadow_count("match") == before + 1
    assert [m.content for m in first_round if isinstance(m, AIMessage)] == ["A1"]
    assert run_state.values["final_answer"] == "Đã trả lời."


@pytest.mark.anyio
async def test_free_loop_shadow_disabled_skips_compare_entirely(monkeypatch):
    monkeypatch.setattr(app_settings, "HISTORY_EVENT_PROJECTOR_ENABLED", False)
    monkeypatch.setattr(app_settings, "HISTORY_EVENT_PROJECTOR_SHADOW_ENABLED", False)
    history = [
        {"role": "user", "content": "Q1"},
        {"role": "assistant", "content": "A1"},
    ]
    events = [_ev(1, "message.assistant", message_id="a1", content="khác")]
    before_match, before_mismatch = _shadow_count("match"), _shadow_count("mismatch")

    _gateway, _state, first_round = await _run_turn_with_events(history, events)

    assert _shadow_count("match") == before_match
    assert _shadow_count("mismatch") == before_mismatch
    assert [m.content for m in first_round if isinstance(m, AIMessage)] == ["A1"]


@pytest.mark.anyio
async def test_free_loop_cutover_uses_log_projection_only_when_enabled(monkeypatch):
    monkeypatch.setattr(app_settings, "HISTORY_EVENT_PROJECTOR_SHADOW_ENABLED", False)
    history = [
        {"role": "user", "content": "Q1"},
        {"role": "assistant", "content": "bản cũ"},
    ]
    events = [
        _ev(1, "message.user", message_id="u1", content="Q1"),
        _ev(2, "message.assistant", message_id="a1", content="bản từ log"),
    ]

    # Flag off: legacy projection, event content must not leak in.
    monkeypatch.setattr(app_settings, "HISTORY_EVENT_PROJECTOR_ENABLED", False)
    _gw, _st, first_round = await _run_turn_with_events(history, events)
    assert [m.content for m in first_round if isinstance(m, AIMessage)] == ["bản cũ"]

    # Flag on + events present: the log projection is used.
    monkeypatch.setattr(app_settings, "HISTORY_EVENT_PROJECTOR_ENABLED", True)
    _gw, _st, first_round = await _run_turn_with_events(history, events)
    assert [m.content for m in first_round if isinstance(m, AIMessage)] == ["bản từ log"]

    # Flag on + no events: fall back to the legacy projection.
    _gw, _st, first_round = await _run_turn_with_events(history, [])
    assert [m.content for m in first_round if isinstance(m, AIMessage)] == ["bản cũ"]


# --------------------------------------------------------------- backfill

def _load_backfill_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "backfill_session_events.py"
    spec = importlib.util.spec_from_file_location("backfill_session_events", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fake_message(role, content, metadata=None, status=MessageStatus.COMPLETED):
    return SimpleNamespace(
        id=uuid.uuid4(),
        role=role,
        content=content,
        status=status,
        metadata_=metadata or {},
        is_deleted=False,
        parent_id=None,
        created_at=None,
    )


def test_backfill_orders_by_parent_chain_when_timestamps_skew():
    # An assistant row can carry an earlier created_at than its user parent;
    # backfill must follow parent_id, not timestamps, or events invert.
    from datetime import datetime, timedelta, timezone

    module = _load_backfill_module()
    user = _fake_message(MessageRole.USER, "Q?")
    assistant = _fake_message(MessageRole.ASSISTANT, "A!")
    base = datetime.now(timezone.utc)
    user.created_at = base
    assistant.created_at = base - timedelta(seconds=30)
    assistant.parent_id = user.id
    ordered = module._order_by_branch([assistant, user])
    assert [m.id for m in ordered] == [user.id, assistant.id]
    events, _stats = module.build_backfill_events(ordered)
    assert [e["event_type"] for e in events] == [
        "turn.started",
        "message.user",
        "message.assistant",
        "turn.finished",
    ]


def test_backfill_builds_projector_sufficient_events_and_is_idempotent():
    module = _load_backfill_module()
    user = _fake_message(MessageRole.USER, "Q1")
    assistant = _fake_message(
        MessageRole.ASSISTANT,
        "A1",
        metadata={"tool_records": [_TOOL_RECORD]},
    )
    messages = [user, assistant]

    events, stats = module.build_backfill_events(messages)
    assert stats == {"messages": 2, "skipped_existing": 0, "events": 6}
    assert [e["event_type"] for e in events] == [
        "turn.started",
        "message.user",
        "tool.call",
        "tool.result",
        "message.assistant",
        "turn.finished",
    ]
    assert events[0]["payload"]["backfilled"] is True
    assert events[2]["payload"]["call_id"] == "call-1"
    assert events[2]["payload"]["args"] == {"query": "nghỉ phép"}
    assert events[4]["payload"]["content"] == "A1"
    assert events[5]["payload"] == {"status": "completed", "backfilled": True}

    # The built events project back to the recorded conversation.
    projected = project_messages_from_events(events)
    assert [type(m).__name__ for m in projected] == [
        "HumanMessage", "AIMessage", "ToolMessage"
    ]

    # Second pass with the now-existing ids: nothing new is created.
    existing = {
        e["payload"]["message_id"]
        for e in events
        if e["event_type"] in ("message.user", "message.assistant")
    }
    events2, stats2 = module.build_backfill_events(messages, existing)
    assert events2 == []
    assert stats2 == {"messages": 0, "skipped_existing": 2, "events": 0}


def test_backfill_dry_run_writes_nothing_and_apply_is_idempotent():
    module = _load_backfill_module()
    session_id = uuid.uuid4()
    messages = [
        _fake_message(MessageRole.USER, "Q1"),
        _fake_message(MessageRole.ASSISTANT, "A1"),
    ]
    appends: list = []

    def fake_append(sid, evts):
        appends.append((sid, list(evts)))

    dry = module.backfill_one_session(
        session_id, messages, set(), dry_run=True, append_fn=fake_append
    )
    assert appends == []
    assert dry["messages"] == 2 and dry["sessions_backfilled"] == 1

    applied = module.backfill_one_session(
        session_id, messages, set(), dry_run=False, append_fn=fake_append
    )
    assert len(appends) == 1 and appends[0][0] == session_id
    assert applied["messages"] == 2

    existing = {
        e["payload"]["message_id"]
        for e in appends[0][1]
        if e["event_type"] in ("message.user", "message.assistant")
    }
    again = module.backfill_one_session(
        session_id, messages, existing, dry_run=False, append_fn=fake_append
    )
    assert len(appends) == 1  # no second write
    assert again["messages"] == 0 and again["skipped_existing"] == 2
