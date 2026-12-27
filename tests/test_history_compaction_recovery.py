"""Production compaction (final aspects): overflow recovery, manual
``/compact``, and ``history.checkpoint`` events on every chat path.

Covers: the provider-overflow classifier (OpenAI/Anthropic/Google phrasing
vs ordinary 400s), the one-shot ``run_with_overflow_recovery`` wrapper and
its wiring into ``AgentLoopRunner`` (fake host/gateway: first call throws
overflow -> forced compaction with the fake summarizer called exactly once
-> retry succeeds; second overflow -> original error, no third call;
flag off -> legacy behaviour; normal turns never summarize), forced
prepare-time compaction for ``/compact`` in both modes, and the settle-time
checkpoint event + projector replacement semantics.
"""
from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.config.settings import settings
from app.core.llm.retry import is_context_overflow_error
from app.core.llm.types import LLMError, LLMFailureCode
from app.services.agent.commands import list_commands, resolve_command, resolve_commands
from app.services.chat.compaction_recovery import (
    compact_history_entries_async,
    run_with_overflow_recovery,
)
from app.services.chat.event_projector import project_messages_from_events
from app.services.chat.preparer import ChatStreamPreparer
from app.shared.enums import MessageRole


def _overflow(message: str = "This model's maximum context length is 128000 tokens."):
    return LLMError(LLMFailureCode.INVALID_REQUEST, message, status_code=400)


# ---------------------------------------------------------------- classifier

@pytest.mark.parametrize("message", [
    # OpenAI
    "This model's maximum context length is 128000 tokens. However, your request contains 201000 tokens.",
    "Error code: 400 - {'error': {'message': '...', 'type': 'invalid_request_error', 'code': 'context_length_exceeded'}}",
    # Anthropic
    "prompt is too long: 213462 tokens > 200000 maximum",
    "input length and `max_tokens` exceed context limit: 210000 + 4096 > 200000",
    # Google
    "The input token count (231072) exceeds the maximum number of tokens allowed (1048576).",
    "Your input token count exceeds the maximum number of tokens that can be processed.",
])
def test_overflow_classifier_matches_provider_phrasing(message):
    err = LLMError(LLMFailureCode.INVALID_REQUEST, message, status_code=400)
    assert is_context_overflow_error(err) is True


def test_overflow_classifier_unwraps_causes_and_sdk_shapes():
    wrapped = RuntimeError("agent loop failed")
    try:
        raise wrapped from _overflow("prompt is too long: 999 tokens > 100 maximum")
    except RuntimeError as exc:
        assert is_context_overflow_error(exc) is True

    class _SdkBadRequest(Exception):
        status_code = 400

    assert is_context_overflow_error(
        _SdkBadRequest("maximum context length is 8192 tokens")
    ) is True
    assert is_context_overflow_error(_SdkBadRequest("Unsupported parameter: `tools`")) is False


def test_overflow_classifier_rejects_ordinary_errors():
    # Ordinary 400: invalid request family but no overflow phrase.
    assert is_context_overflow_error(
        LLMError(LLMFailureCode.INVALID_REQUEST, "Unsupported value: 'temperature' is invalid", status_code=400)
    ) is False
    assert is_context_overflow_error(RuntimeError("provider down")) is False
    # Overflow words under a non-invalid-request code are not an overflow.
    assert is_context_overflow_error(
        LLMError(LLMFailureCode.RATE_LIMITED, "maximum context length hit on this key", status_code=429)
    ) is False
    assert is_context_overflow_error(None) is False


# ------------------------------------------------------------------- helper

@pytest.mark.anyio
async def test_run_with_overflow_recovery_retries_once_after_rebuild():
    calls: list = []
    rebuilds = 0

    async def operation(rebuilt=None):
        calls.append(rebuilt)
        if rebuilt is None:
            raise _overflow()
        return "answered"

    async def rebuild():
        nonlocal rebuilds
        rebuilds += 1
        return "compacted-input"

    result = await run_with_overflow_recovery(operation, rebuild=rebuild)
    assert result == "answered"
    assert calls == [None, "compacted-input"]
    assert rebuilds == 1


@pytest.mark.anyio
async def test_run_with_overflow_recovery_second_overflow_surfaces_original():
    calls = 0
    original = _overflow("prompt is too long: first")

    async def operation(rebuilt=None):
        nonlocal calls
        calls += 1
        if rebuilt is None:
            raise original
        raise _overflow("prompt is too long: second")

    with pytest.raises(LLMError) as excinfo:
        await run_with_overflow_recovery(operation, rebuild=lambda: "rebuilt")
    assert excinfo.value is original
    assert calls == 2  # exactly one retry, never a third call


@pytest.mark.anyio
async def test_run_with_overflow_recovery_edge_cases():
    # Flag off: legacy behaviour, rebuild never invoked.
    rebuild_calls = 0

    async def failing(rebuilt=None):
        raise _overflow()

    def rebuild():
        nonlocal rebuild_calls
        rebuild_calls += 1
        return "x"

    with pytest.raises(LLMError):
        await run_with_overflow_recovery(failing, rebuild=rebuild, enabled=False)
    assert rebuild_calls == 0

    # Rebuild cannot shrink history -> original error, operation runs once.
    op_calls = 0

    async def failing_once(rebuilt=None):
        nonlocal op_calls
        op_calls += 1
        raise _overflow()

    with pytest.raises(LLMError):
        await run_with_overflow_recovery(failing_once, rebuild=lambda: None)
    assert op_calls == 1

    # Non-overflow errors never trigger a rebuild.
    async def plain_failure(rebuilt=None):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        await run_with_overflow_recovery(plain_failure, rebuild=rebuild)
    assert rebuild_calls == 0

    # Normal turn: no rebuild, single call.
    async def ok(rebuilt=None):
        return "fine"

    assert await run_with_overflow_recovery(ok, rebuild=rebuild) == "fine"
    assert rebuild_calls == 0


# ------------------------------------------------------- entry-level compact

def _entry(role, content, message_id=None):
    return {
        "role": role,
        "content": content,
        "message_id": str(message_id or uuid.uuid4()),
        "citations": [],
    }


@pytest.mark.anyio
async def test_compact_history_entries_llm_path_keeps_newest_pair():
    u1 = _entry("user", "OLD-QUESTION " + "filler " * 200)
    a1 = _entry("assistant", "OLD-ANSWER [1] " + "filler " * 200)
    u2 = _entry("user", "NEWEST-QUESTION")
    a2 = _entry("assistant", "NEWEST-ANSWER [2]")
    entries = [u1, a1, u2, a2]

    summarize_calls = []

    async def fake_summarize(system, human):
        summarize_calls.append(human)
        return "Tóm tắt cũ: phụ cấp 180 USD [1]."

    result = await compact_history_entries_async(entries, llm_summarize=fake_summarize)
    assert result is not None
    new_entries, checkpoint = result
    assert len(summarize_calls) == 1
    assert "OLD-QUESTION" in summarize_calls[0]
    # Older entries became excerpts; newest pair verbatim.
    assert new_entries[0]["content"].startswith("- USER: OLD-QUESTION")
    assert new_entries[2:] == [u2, a2]
    assert checkpoint["reason"] == "overflow_recovery"
    assert checkpoint["covered_through_id"] == a1["message_id"]
    assert checkpoint["covered_count"] == 2
    assert checkpoint["summary"] == checkpoint["content"]
    assert "Tóm tắt cũ" in checkpoint["content"]


@pytest.mark.anyio
async def test_compact_history_entries_fallback_and_nothing_cases():
    u1 = _entry("user", "OLD-QUESTION\n" + "filler line\n" * 100)
    a1 = _entry("assistant", "OLD-ANSWER\n" + "filler line\n" * 100)
    u2 = _entry("user", "NEWEST-QUESTION")
    a2 = _entry("assistant", "NEWEST-ANSWER")
    entries = [u1, a1, u2, a2]

    async def failing_summarize(system, human):
        raise RuntimeError("provider down")

    result = await compact_history_entries_async(entries, llm_summarize=failing_summarize)
    assert result is not None
    _new, checkpoint = result
    assert "extractive" in checkpoint["content"]

    # Only the newest pair exists: nothing older to compact.
    calls = 0

    async def counting_summarize(system, human):
        nonlocal calls
        calls += 1
        return "summary"

    assert await compact_history_entries_async(
        [u2, a2], llm_summarize=counting_summarize
    ) is None
    assert calls == 0

    # Block not smaller than the older verbatim span -> no retry material.
    short_old = [_entry("user", "hi"), _entry("assistant", "hello there"), u2, a2]

    async def verbose_summarize(system, human):
        return "x" * 5000

    assert await compact_history_entries_async(
        short_old, llm_summarize=verbose_summarize
    ) is None


# ------------------------------------------------------------- loop wiring

class _OverflowGateway:
    """First stream raises overflow; later streams follow the script."""

    def __init__(self, *, always_overflow=False):
        self.calls = 0
        self.always_overflow = always_overflow

    async def complete(self, prepared, messages, tools=None):  # pragma: no cover
        raise NotImplementedError

    async def stream(self, prepared, messages):
        self.calls += 1
        if self.always_overflow or self.calls == 1:
            raise _overflow()
        yield SimpleNamespace(delta_text="Đã trả lời sau khi nén.", tool_calls=())


def _overflow_history():
    return [
        _entry("user", "OLD-QUESTION " + "filler " * 300),
        _entry("assistant", "OLD-ANSWER " + "filler " * 300),
        _entry("user", "NEWEST-QUESTION"),
        _entry("assistant", "NEWEST-ANSWER"),
    ]


async def _run_free_loop_with_gateway(gateway, history, *, summarizer):
    from test_chat_free_loop import _CountingHost, _make_registry, _native_resolver, _run_state

    from app.services.agent.runtime.loop import AgentLoopRunner
    from app.services.agent.runtime.stream_bus import StreamBus

    registry, _calls = _make_registry()
    host = _CountingHost(registry, _native_resolver(gateway))
    run_state = _run_state(conversation_history=history)
    bus = StreamBus(run_id=str(run_state.identity.run_id))
    config = {"configurable": {"history_compaction_summarize": summarizer}}
    await AgentLoopRunner(host=host, bus=bus).run(run_state, config)
    return run_state


@pytest.mark.anyio
async def test_loop_overflow_recovery_compacts_once_and_answers(monkeypatch):
    monkeypatch.setattr(settings, "HISTORY_COMPACTION_OVERFLOW_RECOVERY_ENABLED", True)
    gateway = _OverflowGateway()
    summarize_calls = []

    async def fake_summarize(system, human):
        summarize_calls.append(human)
        return "Tóm tắt phần cũ."

    run_state = await _run_free_loop_with_gateway(
        gateway, _overflow_history(), summarizer=fake_summarize
    )

    assert gateway.calls == 2  # overflow attempt + one retry, no more
    assert len(summarize_calls) == 1
    assert "OLD-QUESTION" in summarize_calls[0]
    assert run_state.values["final_answer"] == "Đã trả lời sau khi nén."
    checkpoint = run_state.values["history_checkpoint"]
    assert checkpoint["reason"] == "overflow_recovery"
    assert checkpoint["covered_count"] == 2
    events = run_state.values.get("session_events") or []
    checkpoint_events = [e for e in events if e.get("event_type") == "history.checkpoint"]
    assert len(checkpoint_events) == 1
    assert checkpoint_events[0]["payload"]["reason"] == "overflow_recovery"
    # Older history entries were replaced by excerpts in the restored state.
    assert run_state.values["conversation_history"][0]["content"].startswith("- USER:")


@pytest.mark.anyio
async def test_loop_overflow_second_failure_surfaces_without_third_call(monkeypatch):
    monkeypatch.setattr(settings, "HISTORY_COMPACTION_OVERFLOW_RECOVERY_ENABLED", True)
    gateway = _OverflowGateway(always_overflow=True)
    summarize_calls = []

    async def fake_summarize(system, human):
        summarize_calls.append(human)
        return "Tóm tắt phần cũ."

    with pytest.raises(Exception) as excinfo:
        await _run_free_loop_with_gateway(
            gateway, _overflow_history(), summarizer=fake_summarize
        )
    assert is_context_overflow_error(excinfo.value) is True
    assert gateway.calls == 2
    assert len(summarize_calls) == 1


@pytest.mark.anyio
async def test_loop_overflow_flag_off_and_normal_turn_skip_summarize(monkeypatch):
    # Flag off: legacy behaviour — the overflow surfaces immediately.
    monkeypatch.setattr(settings, "HISTORY_COMPACTION_OVERFLOW_RECOVERY_ENABLED", False)
    gateway = _OverflowGateway()
    summarize_calls = []

    async def fake_summarize(system, human):
        summarize_calls.append(human)
        return "Tóm tắt phần cũ."

    with pytest.raises(Exception):
        await _run_free_loop_with_gateway(
            gateway, _overflow_history(), summarizer=fake_summarize
        )
    assert gateway.calls == 1
    assert summarize_calls == []

    # Normal turn (no overflow): summarizer never invoked.
    monkeypatch.setattr(settings, "HISTORY_COMPACTION_OVERFLOW_RECOVERY_ENABLED", True)

    class _OkGateway(_OverflowGateway):
        async def stream(self, prepared, messages):
            self.calls += 1
            yield SimpleNamespace(delta_text="Trả lời thường.", tool_calls=())

    ok_gateway = _OkGateway()
    run_state = await _run_free_loop_with_gateway(
        ok_gateway, _overflow_history(), summarizer=fake_summarize
    )
    assert ok_gateway.calls == 1
    assert summarize_calls == []
    assert run_state.values["final_answer"] == "Trả lời thường."
    assert "history_checkpoint" not in run_state.values


# ------------------------------------------------------- manual /compact prep

def _fake_message(role, content):
    return SimpleNamespace(
        id=uuid.uuid4(), role=MessageRole(role), content=content, metadata_={},
    )


def _preparer_with_history(history):
    preparer = ChatStreamPreparer.__new__(ChatStreamPreparer)
    preparer._load_branch_history = lambda sid, pid: list(history)  # type: ignore[method-assign]
    return preparer


@pytest.mark.anyio
async def test_manual_compact_forces_compaction_below_trigger(monkeypatch):
    # Default trigger is far above this history: only force_compact compacts.
    older = [
        _fake_message("user", "Câu hỏi cũ về phụ cấp ăn."),
        _fake_message("assistant", "Đáp án cũ 180 USD [1]."),
    ]
    newest = [
        _fake_message("user", "Câu hỏi mới nhất."),
        _fake_message("assistant", "Đáp án mới nhất [2]."),
    ]
    preparer = _preparer_with_history([*older, *newest])

    summarize_calls = []

    async def fake_summarize(system, human):
        summarize_calls.append(human)
        return "## Tóm tắt\nPhụ cấp 180 USD [1]."

    messages, history_ctx = await preparer.build_conversation_context_async(
        uuid.uuid4(), "hỏi tiếp?", uuid.uuid4(),
        llm_summarize=fake_summarize,
        force_compact=True, compaction_reason="manual_compact",
        record_history_checkpoint=True,
    )
    assert len(summarize_calls) == 1
    assert preparer.last_history_checkpoint is not None
    checkpoint = preparer.last_history_checkpoint
    assert checkpoint["reason"] == "manual_compact"
    assert checkpoint["covered_through_id"] == str(older[-1].id)
    assert checkpoint["covered_count"] == 2
    contents = [m["content"] for m in messages]
    assert any("structured checkpoint" in c for c in contents)
    assert "Đáp án mới nhất [2]." in contents  # newest pair verbatim
    assert messages[-1]["content"] == "hỏi tiếp?"
    assert [e["message_id"] for e in history_ctx] == [
        str(m.id) for m in [*older, *newest]
    ]


@pytest.mark.anyio
async def test_manual_compact_short_history_answers_without_checkpoint():
    pair = [
        _fake_message("user", "Câu hỏi duy nhất."),
        _fake_message("assistant", "Đáp án duy nhất."),
    ]
    preparer = _preparer_with_history(pair)

    async def fake_summarize(system, human):  # pragma: no cover - must not run
        raise AssertionError("summarizer must not run when nothing to compact")

    messages, _ctx = await preparer.build_conversation_context_async(
        uuid.uuid4(), "hỏi tiếp?", uuid.uuid4(),
        llm_summarize=fake_summarize,
        force_compact=True, compaction_reason="manual_compact",
    )
    assert preparer.last_history_checkpoint is None
    assert messages[-2]["content"] == "Đáp án duy nhất."
    assert messages[-1]["content"] == "hỏi tiếp?"


def test_compact_command_registry_and_dto():
    compact = resolve_command("compact")
    assert compact is not None
    assert compact.available is True
    assert compact.citation_mode is None
    assert compact.instruction == ""
    for mode in ("normal", "chat"):
        assert [d.id for d in resolve_commands(["compact"], mode)] == ["compact"]
    payload = list_commands()
    assert "compact" in [c["id"] for c in payload["commands"]]
    assert "compact" not in [c["id"] for c in payload["unavailable"]]
    by_id = {c["id"]: c for c in payload["commands"]}
    assert by_id["compact"]["applicable_modes"] == ["normal", "chat", "plan"]
    assert by_id["compact"]["available"] is True

    from app.schemas.dto.chat import ChatStreamRequest

    req = ChatStreamRequest.model_validate({
        "session_id": str(uuid.uuid4()), "message": "hỏi tiếp?",
        "commands": ["compact"],
    })
    assert req.commands == ["compact"]
    req_single = ChatStreamRequest.model_validate({
        "session_id": str(uuid.uuid4()), "message": "hỏi tiếp?", "command": "compact",
    })
    assert req_single.command == "compact"


# ------------------------------------------- settle checkpoint event + dedupe

def test_grounded_settle_emits_exactly_one_checkpoint_event(monkeypatch):
    from test_session_events import _outcome_setup

    env = _outcome_setup(monkeypatch)
    env.prepared.history_checkpoint = {
        "content": "[LLM-compacted earlier conversation] summary",
        "summary": "[LLM-compacted earlier conversation] summary",
        "covered_through_id": str(uuid.uuid4()),
        "covered_count": 4,
        "version": "v1",
        "reason": "manual_compact",
    }
    env.handler.mark_completed(env.prepared, "Đáp án", 10, 5, 0.0, None, session_events=[])

    checkpoints = [r for r in env.db.rows if r.event_type == "history.checkpoint"]
    assert len(checkpoints) == 1
    payload = checkpoints[0].payload
    assert payload["reason"] == "manual_compact"
    assert payload["covered_count"] == 4
    assert payload["content"] == payload["summary"]
    assert payload["version"] == "v1"


def test_settle_checkpoint_without_reason_defaults_to_trigger(monkeypatch):
    from test_session_events import _outcome_setup

    env = _outcome_setup(monkeypatch)
    env.prepared.history_checkpoint = {
        "summary": "legacy summary",
        "covered_through_id": str(uuid.uuid4()),
        "covered_count": 2,
        "version": "v1",
    }
    env.handler.mark_completed(env.prepared, "Đáp án", 10, 5, 0.0, None, session_events=[])

    checkpoints = [r for r in env.db.rows if r.event_type == "history.checkpoint"]
    assert len(checkpoints) == 1
    assert checkpoints[0].payload["reason"] == "trigger"
    assert checkpoints[0].payload["content"] == "legacy summary"


def test_realtime_head_and_settle_checkpoint_dedupe_to_one():
    from app.services.chat.session_events import missing_session_events

    checkpoint_event = {
        "event_type": "history.checkpoint",
        "payload": {
            "content": "summary", "summary": "summary",
            "covered_through_id": "a1", "covered_count": 2,
            "version": "v1", "reason": "trigger",
        },
    }
    existing = [SimpleNamespace(
        event_type=checkpoint_event["event_type"], payload=checkpoint_event["payload"],
    )]
    # Settle rebuilds the same payload: dedupe drops it (already realtime).
    assert missing_session_events(existing, [checkpoint_event]) == []
    # A genuinely new second checkpoint in the same settle is preserved.
    newer = {
        "event_type": "history.checkpoint",
        "payload": {**checkpoint_event["payload"], "reason": "overflow_recovery"},
    }
    assert missing_session_events(existing, [checkpoint_event, newer]) == [newer]


# ------------------------------------------------------------------ projector

def _ev(seq, event_type, **payload):
    return {"event_type": event_type, "payload": payload, "seq": seq}


def test_projector_checkpoint_replaces_covered_messages_branch_mode():
    events = [
        _ev(1, "message.user", message_id="u1", content="Q1 cũ"),
        _ev(2, "message.assistant", message_id="a1", content="A1 cũ"),
        _ev(3, "message.user", message_id="u2", content="Q2 cũ"),
        _ev(4, "message.assistant", message_id="a2", content="A2 cũ"),
        _ev(5, "message.user", message_id="u3", content="Q3 mới"),
        _ev(6, "message.assistant", message_id="a3", content="A3 mới"),
        _ev(7, "history.checkpoint", content="[compacted] tóm tắt",
            summary="[compacted] tóm tắt", covered_through_id="a2",
            covered_count=4, version="v1", reason="manual_compact"),
    ]
    projected = project_messages_from_events(
        events, branch_message_ids=["u1", "a1", "u2", "a2", "u3", "a3"],
    )
    assert isinstance(projected[0], SystemMessage)
    assert projected[0].content == "[compacted] tóm tắt"
    assert [(type(m).__name__, m.content) for m in projected[1:]] == [
        ("HumanMessage", "Q3 mới"),
        ("AIMessage", "A3 mới"),
    ]


def test_projector_checkpoint_replaces_covered_messages_unanchored():
    events = [
        _ev(1, "message.user", message_id="u1", content="Q1 cũ", parent_message_id=None),
        _ev(2, "message.assistant", message_id="a1", content="A1 cũ", parent_message_id="u1"),
        _ev(3, "message.user", message_id="u2", content="Q2 mới", parent_message_id="a1"),
        _ev(4, "message.assistant", message_id="a2", content="A2 mới", parent_message_id="u2"),
        _ev(5, "history.checkpoint", content="[compacted]",
            covered_through_id="a1", covered_count=2, version="v1"),
    ]
    projected = project_messages_from_events(events)
    assert isinstance(projected[0], SystemMessage)
    assert projected[0].content == "[compacted]"
    assert [m.content for m in projected[1:]] == ["Q2 mới", "A2 mới"]


def test_projector_legacy_checkpoint_without_covered_id_keeps_position():
    events = [
        _ev(1, "message.user", message_id="u1", content="Q1"),
        _ev(2, "history.checkpoint", content="[compacted earlier conversation]"),
        _ev(3, "message.assistant", message_id="a1", content="A1"),
    ]
    projected = project_messages_from_events(events)
    assert isinstance(projected[1], SystemMessage)
    assert [m.content for m in projected if not isinstance(m, SystemMessage)] == ["Q1", "A1"]
