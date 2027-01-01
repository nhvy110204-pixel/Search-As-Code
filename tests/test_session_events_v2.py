from types import SimpleNamespace
import pytest

from app.services.chat.event_projector import project_messages_from_events
from app.services.chat.session_events import (
    LoopEventBuffer, missing_session_events, settle_open_tool_calls,
)


def event(kind, **payload):
    return {"event_type": kind, "payload": payload}


def test_realtime_buffer_commits_head_once_and_keeps_settlement_copy():
    writes = []
    sink = SimpleNamespace(append=lambda events: writes.append(events) or True)
    head = [event("turn.started")]
    buffer = LoopEventBuffer(sink, head)
    first = event("tool.call", call_id="a")
    second = event("tool.result", call_id="a")
    buffer.append(first)
    buffer.append(second)
    assert writes == [[*head, first], [second]]
    assert list(buffer) == [first, second]


def test_failed_realtime_writer_stops_until_settlement():
    writes = []
    sink = SimpleNamespace(append=lambda events: writes.append(events) or False)
    buffer = LoopEventBuffer(sink, [])
    buffer.append(event("tool.call", call_id="a"))
    buffer.append(event("tool.result", call_id="a"))
    assert len(writes) == 1
    assert len(buffer) == 2


def test_settlement_distinguishes_dispatch_and_unknown():
    events = [
        event("tool.call", call_id="a", name="first"),
        event("tool.call", call_id="b", name="second"),
        event("tool.dispatch", call_id="b"),
        event("tool.call", call_id="c", name="third"),
        event("tool.result", call_id="c", status="completed"),
    ]
    results = settle_open_tool_calls(events)
    assert [r["payload"]["status"] for r in results] == [
        "ABORTED_BEFORE_DISPATCH", "TOOL_OUTCOME_UNKNOWN",
    ]


def test_reconciliation_preserves_repeated_events():
    one = event("loop.round", round=1)
    existing = [SimpleNamespace(**one)]
    assert missing_session_events(existing, [one, one]) == [one]


def test_projection_uses_branch_order_and_skips_missing_ids():
    rows = [
        SimpleNamespace(**event("message.assistant", message_id="a", content="Answer")),
        SimpleNamespace(**event("message.user", message_id="u", content="Question")),
    ]
    projected = project_messages_from_events(rows, branch_message_ids=["u", "a"])
    assert [(type(m).__name__, m.content) for m in projected] == [
        ("HumanMessage", "Question"),
        ("AIMessage", "Answer"),
    ]
    partial = project_messages_from_events(rows, branch_message_ids=["u", "missing"])
    assert [(type(m).__name__, m.content) for m in partial] == [
        ("HumanMessage", "Question"),
    ]


@pytest.mark.anyio
async def test_free_loop_emits_realtime_milestones():
    from test_chat_free_loop import (
        _CountingHost, _ScriptedGateway, _TOOL_CALL, _make_registry,
        _native_resolver, _run, _run_state,
    )

    writes = []
    sink = SimpleNamespace(append=lambda events: writes.extend(events) or True)
    gateway = _ScriptedGateway([
        {"text": "Tra cứu.", "tool_calls": (_TOOL_CALL,)},
        {"text": "Hoàn tất."},
    ])
    registry, _ = _make_registry()
    host = _CountingHost(registry, _native_resolver(gateway))
    state = _run_state()
    state.values["_session_event_sink"] = (sink, [event("turn.started")])
    await _run(host, state)
    kinds = [row["event_type"] for row in writes]
    assert kinds[:3] == ["turn.started", "loop.tool_step_frozen", "loop.model_request"]
    assert kinds.index("tool.call") < kinds.index("tool.dispatch") < kinds.index("tool.result")
    assert kinds.count("loop.model_request") == 2


@pytest.mark.anyio
async def test_stream_reported_route_is_recorded_separately_from_request():
    from test_chat_free_loop import (
        _CountingHost, _ScriptedGateway, _make_registry,
        _native_resolver, _run, _run_state,
    )

    class ReportedGateway(_ScriptedGateway):
        async def stream(self, prepared, messages):
            async for chunk in super().stream(prepared, messages):
                chunk.provider = "google"
                chunk.model = "gemini-test"
                yield chunk

    writes = []
    sink = SimpleNamespace(append=lambda events: writes.extend(events) or True)
    registry, _ = _make_registry()
    gateway = ReportedGateway([{"chunks": ["Xin ", "chào"]}])
    host = _CountingHost(registry, _native_resolver(gateway))
    state = _run_state()
    state.values["_session_event_sink"] = (sink, [event("turn.started")])
    await _run(host, state)
    responses = [row["payload"] for row in writes if row["event_type"] == "loop.model_response"]
    assert responses == [{"round": 1, "actual_provider": "google", "actual_model": "gemini-test"}]
    assert next(row for row in writes if row["event_type"] == "loop.model_request")["payload"]["round"] == 1
