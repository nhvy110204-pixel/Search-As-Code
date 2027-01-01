"""Mode Thường (chat / FREE_LOOP): registry/router + free-loop runner +
tool-history projector/persistence shape.

Fake host/gateway pattern mirrors test_capability_routing.py and
test_agent_tools_t1_t3_t2.py: a scripted gateway behind a resolver seam,
a stubbed tool registry, and host step counters proving the free loop
never touches planner/facet/citation stages.
"""
from __future__ import annotations

import uuid
from dataclasses import replace
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from pydantic import BaseModel

from app.services.agent.modes.contract import AgentMode, BudgetProfile, LoopStrategy, ModeSnapshot
from app.services.agent.modes.registry import build_default_mode_registry
from app.services.agent.modes.router import ModeRouter
from app.services.agent.runtime.loop import AgentLoopRunner
from app.services.agent.runtime.state import AgentRunState, RunIdentity
from app.services.agent.runtime.stream_bus import StreamBus
from app.services.agent.tools.contract import ToolDefinition, ToolMode, ToolResult
from app.services.agent.tools.registry import AgentToolRegistry
from app.services.chat.event_projection import project_messages_from_events
from app.services.chat.preparer import ChatStreamPreparer
from app.services.chat.outcome import ChatStreamOutcomeHandler
from app.shared.enums import MessageRole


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
    monkeypatch.setattr(
        "app.services.agent.tools.registry.ToolCallAuditService", _AuditFake
    )


# --------------------------------------------------------------- registry/router

def test_chat_mode_resolves_to_free_loop_definition():
    registry = build_default_mode_registry(["normal", "plan", "sac", "chat"])
    chat = registry.get("chat")
    assert chat.id == AgentMode.CHAT
    assert chat.display_name == "Thường"
    assert chat.stages == ("model_loop",)
    assert chat.loop_strategy == LoopStrategy.FREE_LOOP
    assert chat.budget_profile.max_turns == 8
    assert chat.budget_profile.tool_call_budget_per_run == 10
    assert chat.approval_gates == ("ask_user",)
    assert chat.fallback_route == "direct_rag_fallback"


def test_unknown_mode_still_fails_closed_to_normal():
    registry = build_default_mode_registry(["normal", "plan", "sac", "chat"])
    assert registry.get("banana").id == AgentMode.NORMAL
    router = ModeRouter(registry)
    assert router.resolve_requested("banana") is None
    assert router.resolve_requested("chat") == "chat"
    snap = router.resolve(state_mode="chat")
    assert snap.mode_id == "chat"
    assert snap.loop_strategy == "free_loop"


def test_preferences_payload_has_chat_and_sac_labels():
    from app.services.user.preferences_service import build_preferences_payload

    payload = build_preferences_payload({})
    modes = {m["id"]: m for m in payload["modes"]}
    assert modes["chat"]["label"] == "Thường"
    assert modes["chat"]["available"] is True
    assert modes["sac"]["label"] == "SaC"


# --------------------------------------------------------------- fakes

class _QueryArgs(BaseModel):
    query: str = ""


class _CodeArgs(BaseModel):
    code: str = ""


class _FakePrepared:
    provider = "fake"
    model = "fake-model"

    def __init__(self, tools=()):
        self.tools = tuple(tools or ())


class _ScriptedGateway:
    """Plays queued rounds; captures messages + tools seen per stream call."""

    def __init__(self, rounds):
        self.rounds = list(rounds)
        self.stream_calls = 0
        self.captured_messages: list[list] = []
        self.captured_tools: list[list] = []

    async def complete(self, prepared, messages, tools=None):
        raise NotImplementedError

    async def stream(self, prepared, messages):
        self.stream_calls += 1
        self.captured_messages.append(list(messages))
        self.captured_tools.append(list(getattr(prepared, "tools", ()) or ()))
        item = self.rounds.pop(0)
        chunks = item.get("chunks")
        if chunks is not None:
            # Multi-chunk round: tool calls ride the finishing chunk,
            # like the real adapters.
            for index, text in enumerate(chunks):
                yield SimpleNamespace(
                    delta_text=text,
                    tool_calls=(
                        tuple(item.get("tool_calls", ()))
                        if index == len(chunks) - 1
                        else ()
                    ),
                )
            return
        yield SimpleNamespace(
            delta_text=item.get("text", ""),
            tool_calls=tuple(item.get("tool_calls", ())),
        )


class _ScriptedGatewayNoNative:
    """No tools channel on complete() -> JSON-action fallback route."""

    def __init__(self, rounds):
        self.rounds = list(rounds)
        self.stream_calls = 0
        self.captured_messages: list[list] = []
        self.captured_tools: list[list] = []

    async def stream(self, prepared, messages):
        self.stream_calls += 1
        self.captured_messages.append(list(messages))
        self.captured_tools.append(list(getattr(prepared, "tools", ()) or ()))
        item = self.rounds.pop(0)
        chunks = item.get("chunks")
        if chunks is not None:
            for text in chunks:
                yield SimpleNamespace(delta_text=text, tool_calls=())
            return
        yield SimpleNamespace(delta_text=item.get("text", ""), tool_calls=())


class _CountingHost:
    """Host double: every classic step counted; free loop must call none."""

    def __init__(self, registry, resolver):
        self.registry = registry
        self.gateway_resolver = resolver
        self.calls: dict[str, int] = {}

    def _count(self, name):
        self.calls[name] = self.calls.get(name, 0) + 1

    async def planner(self, state, config=None):
        self._count("planner")
        return {}

    async def reasoner(self, state, config=None):
        self._count("reasoner")
        return {}

    async def executor(self, state, config=None):
        self._count("executor")
        return {}

    async def execution_validator(self, state, config=None):
        self._count("execution_validator")
        return {}

    async def observer(self, state, config=None):
        self._count("observer")
        return {}

    async def finalizer(self, state, config=None):
        self._count("finalizer")
        return {}

    async def citation_validator(self, state, config=None):
        self._count("citation_validator")
        return {}

    async def memory_extractor(self, state, config=None):
        self._count("memory_extractor")
        return {}

    async def finalize_facets(self, state, config=None):
        self._count("finalize_facets")
        return {}


def _make_registry(handler=None, *, on_call=None):
    registry = AgentToolRegistry()
    calls: list[dict] = []

    async def _handler(ctx, args):
        calls.append(args.model_dump())
        if on_call is not None:
            on_call()
        return ToolResult(content="hit-result")

    registry.register(
        ToolDefinition(
            name="retrieval.query",
            description="Search documents.",
            args_model=_QueryArgs,
            handler=handler or _handler,
            mode=ToolMode.MODEL_CALLABLE,
            concurrency_safe=True,
        )
    )
    return registry, calls


def _native_resolver(gateway):
    def _resolve(cfg, caller, tools=None):
        return gateway, _FakePrepared(tools=tools)

    return _resolve


def _legacy_resolver(gateway):
    def _resolve(cfg, caller):
        return gateway, _FakePrepared()

    return _resolve


def _events_from_history(history):
    events = []
    branch = []
    seq = 0
    prev_id = None
    for entry in history or []:
        if not isinstance(entry, dict):
            continue
        role = str(entry.get("role") or "").strip().lower()
        content = entry.get("content") or ""
        if role == "system":
            seq += 1
            events.append({
                "event_type": "message.system",
                "payload": {"content": content},
                "seq": seq,
            })
            continue
        if role not in ("user", "assistant"):
            continue
        mid = str(entry.get("message_id") or uuid.uuid4())
        branch.append(mid)
        if role == "assistant":
            for record in entry.get("tool_records") or []:
                if not isinstance(record, dict):
                    continue
                seq += 1
                events.append({
                    "event_type": "tool.call",
                    "payload": {
                        "call_id": str(record.get("call_id") or ""),
                        "name": str(record.get("name") or ""),
                        "args": record.get("args") if isinstance(record.get("args"), dict) else {},
                    },
                    "seq": seq,
                })
                seq += 1
                events.append({
                    "event_type": "tool.result",
                    "payload": {
                        "call_id": str(record.get("call_id") or ""),
                        "name": str(record.get("name") or ""),
                        "status": str(record.get("status") or "completed"),
                        "result_summary": str(record.get("result_summary") or ""),
                    },
                    "seq": seq,
                })
            seq += 1
            events.append({
                "event_type": "message.assistant",
                "payload": {
                    "message_id": mid,
                    "parent_message_id": prev_id,
                    "content": content,
                },
                "seq": seq,
            })
        else:
            seq += 1
            events.append({
                "event_type": "message.user",
                "payload": {
                    "message_id": mid,
                    "parent_message_id": prev_id,
                    "content": content,
                },
                "seq": seq,
            })
        prev_id = mid
    return events, branch


def _run_state(*, conversation_history=None, snapshot=None, chat_mode_policy=None):
    run_id = uuid.uuid4()
    identity = RunIdentity(
        run_id=run_id,
        task_id=run_id,
        user_id=uuid.uuid4(),
        project_id=uuid.uuid4(),
        response_language="vi",
        directive="Quy định nghỉ phép là gì?",
    )
    _history_events, _branch_ids = _events_from_history(conversation_history or [])
    values = {
        "task_id": str(run_id),
        "directive": identity.directive,
        "user_id": str(identity.user_id),
        "project_id": str(identity.project_id),
        "messages": [],
        "conversation_history": conversation_history or [],
        "history_events": _history_events,
        "branch_message_ids": _branch_ids,
        "history_evidence": [],
        "history_reuse_approved": False,
        "turns": [],
        "turn_summaries": [],
        "current_turn": 0,
        "max_turns": 10,
        "state_dir": "",
        "evidence_dir": "",
        "state_files": [],
        "selected_evidence": [],
        "selected_evidence_run_id": None,
        "selected_evidence_turn": None,
        "retrieval_artifact_status": "not_run",
        "final_answer": None,
        "evidence": [],
        "evidence_issues": [],
        "validated_evidence": [],
        "citation_validation_results": [],
        "unverified_claims": None,
        "citation_retry_counter": 0,
        "is_complete": False,
        "stop_reason": None,
        "total_sdk_calls": 0,
        "total_tokens": 0,
        "cost_usd": 0.0,
        "_pending_code": None,
        "agent_mode": "chat",
        "chat_mode_policy": chat_mode_policy,
    }
    if snapshot is not None:
        values["mode_snapshot"] = snapshot
    return AgentRunState.from_initial_values(identity, values)


async def _run(host, run_state, bus=None):
    if bus is None:
        bus = StreamBus(run_id=str(run_state.identity.run_id))
    await AgentLoopRunner(host=host, bus=bus).run(run_state, {"configurable": {}})
    events = [e async for e in bus.subscribe(from_seq=0)]
    return events


_TOOL_CALL = {
    "index": 0,
    "id": "call-1",
    "name": "retrieval_query",
    "arguments": '{"query": "nghỉ phép"}',
}


# --------------------------------------------------------------- (a) plain text

@pytest.mark.anyio
async def test_free_loop_plain_text_single_round_no_pipeline_steps():
    gateway = _ScriptedGateway([{"text": "Xin chào, đây là đáp án."}])
    registry, calls = _make_registry()
    host = _CountingHost(registry, _native_resolver(gateway))
    run_state = _run_state()
    events = await _run(host, run_state)

    assert gateway.stream_calls == 1
    assert calls == []
    # No planner/facet/citation/finalizer/reasoner step ran at all.
    assert host.calls == {}
    deltas = [e.payload["content"] for e in events if e.type == "message.delta"]
    assert "".join(deltas) == "Xin chào, đây là đáp án."
    assert run_state.values["final_answer"] == "Xin chào, đây là đáp án."
    assert run_state.values["tool_records"] == []


# --------------------------------------------------------------- (b) tool round

@pytest.mark.anyio
async def test_free_loop_tool_round_narration_kept_and_tool_message_in_round2():
    gateway = _ScriptedGateway(
        [
            {"text": "Tôi sẽ tra cứu quy định. ", "tool_calls": (_TOOL_CALL,)},
            {"text": "Kết quả: nghỉ 12 ngày."},
        ]
    )
    registry, calls = _make_registry()
    host = _CountingHost(registry, _native_resolver(gateway))
    run_state = _run_state()
    events = await _run(host, run_state)

    assert gateway.stream_calls == 2
    assert calls == [{"query": "nghỉ phép"}]
    assert host.calls == {}

    round2 = gateway.captured_messages[1]
    ai_msgs = [m for m in round2 if isinstance(m, AIMessage)]
    tool_msgs = [m for m in round2 if isinstance(m, ToolMessage)]
    # Narration of round 1 is preserved verbatim as the assistant message.
    assert ai_msgs and ai_msgs[0].content == "Tôi sẽ tra cứu quy định. "
    assert ai_msgs[0].tool_calls[0]["id"] == "call-1"
    assert len(tool_msgs) == 1
    assert tool_msgs[0].tool_call_id == "call-1"
    assert "hit-result" in tool_msgs[0].content
    # ToolMessage sits right after its AIMessage in the same conversation.
    assert round2.index(tool_msgs[0]) == round2.index(ai_msgs[0]) + 1

    final = run_state.values["final_answer"]
    assert final == "Tôi sẽ tra cứu quy định. Kết quả: nghỉ 12 ngày."
    deltas = [e.payload["content"] for e in events if e.type == "message.delta"]
    assert "".join(deltas) == final


# --------------------------------------------------------------- (c) ToolStep frozen

@pytest.mark.anyio
async def test_free_loop_schemas_frozen_even_if_registry_gains_tool_mid_loop():
    registry, _calls = _make_registry()

    def _register_late_tool():
        registry.register(
            ToolDefinition(
                name="web.search",
                description="Late tool.",
                args_model=_QueryArgs,
                handler=lambda ctx, args: ToolResult(content="late"),
                mode=ToolMode.MODEL_CALLABLE,
                concurrency_safe=True,
            )
        )

    _registry2, _ = _make_registry(on_call=_register_late_tool)
    registry = _registry2

    gateway = _ScriptedGateway(
        [
            {"text": "Tra cứu trước. ", "tool_calls": (_TOOL_CALL,)},
            {"text": "Xong."},
        ]
    )
    host = _CountingHost(registry, _native_resolver(gateway))
    await _run(host, _run_state())

    names_per_round = [
        [t["function"]["name"] for t in tools] for tools in gateway.captured_tools
    ]
    assert gateway.stream_calls == 2
    assert names_per_round[0] == names_per_round[1]
    assert "web_search" not in names_per_round[1]


# --------------------------------------------------------------- (d) budget/settlement

@pytest.mark.anyio
async def test_free_loop_budget_settlement_then_forced_toolless_round():
    chat_def = build_default_mode_registry(["normal", "chat"]).get("chat")
    # Round budget exhausted after round 1; tool budget remains so the
    # settlement rounds can still execute tools (pattern §1.2).
    small = replace(
        chat_def,
        budget_profile=BudgetProfile(max_turns=1, tool_call_budget_per_run=10),
    )
    snapshot = ModeSnapshot.from_definition(small, source="test")

    tool_round = {"text": "Vẫn cần tra thêm. ", "tool_calls": (_TOOL_CALL,)}
    gateway = _ScriptedGateway(
        [
            dict(tool_round),  # normal round (budget hits right after)
            dict(tool_round),  # settlement 1
            dict(tool_round),  # settlement 2
            dict(tool_round),  # settlement 3
            # Forced round: tools=() but the fake still emits a call ->
            # must be ignored whole; only its text counts.
            {"text": "Đáp án chốt.", "tool_calls": (_TOOL_CALL,)},
        ]
    )
    registry, calls = _make_registry()
    host = _CountingHost(registry, _native_resolver(gateway))
    run_state = _run_state(snapshot=snapshot)
    await _run(host, run_state)

    # Hard ceiling: 1 normal + 3 settlement + 1 forced, never more.
    assert gateway.stream_calls == 5
    # Forced round carried no tools.
    assert gateway.captured_tools[-1] == []
    assert gateway.captured_tools[0] != []
    # The forced round's tool call was ignored: handler ran 4 times only.
    assert len(calls) == 4
    assert run_state.values["final_answer"].endswith("Đáp án chốt.")
    # Finish instruction was appended before the forced round.
    last_messages = gateway.captured_messages[-1]
    assert any(
        isinstance(m, HumanMessage) and "Finish instruction" in str(m.content)
        for m in last_messages
    )


# --------------------------------------------------------------- (e) non-native route

@pytest.mark.anyio
async def test_free_loop_non_native_route_json_action_then_plain_answer():
    gateway = _ScriptedGatewayNoNative(
        [
            {"text": '{"tool": "retrieval.query", "args": {"query": "nghỉ phép"}}'},
            {"text": "Đáp án plain."},
        ]
    )
    registry, calls = _make_registry()
    host = _CountingHost(registry, _legacy_resolver(gateway))
    run_state = _run_state()
    events = await _run(host, run_state)

    assert gateway.stream_calls == 2
    assert calls == [{"query": "nghỉ phép"}]
    # JSON action text never leaks to the user as a delta.
    deltas = [e.payload["content"] for e in events if e.type == "message.delta"]
    assert "".join(deltas) == "Đáp án plain."
    assert run_state.values["final_answer"] == "Đáp án plain."
    # Result travels upstream as text (no ToolMessage pairs on this route).
    round2 = gateway.captured_messages[1]
    assert not any(isinstance(m, ToolMessage) for m in round2)
    assert any(
        isinstance(m, HumanMessage) and "hit-result" in str(m.content)
        for m in round2
    )


@pytest.mark.anyio
async def test_free_loop_non_native_route_plain_text_only():
    gateway = _ScriptedGatewayNoNative([{"text": "Trả lời thường."}])
    registry, calls = _make_registry()
    host = _CountingHost(registry, _legacy_resolver(gateway))
    run_state = _run_state()
    await _run(host, run_state)
    assert gateway.stream_calls == 1
    assert calls == []
    assert run_state.values["final_answer"] == "Trả lời thường."


# --------------------------------------------------------------- sandbox barrier

@pytest.mark.anyio
async def test_free_loop_sandbox_barrier_skips_post_calls():
    ran: list[str] = []

    async def _query(ctx, args):
        ran.append("retrieval.query")
        return ToolResult(content="hit-result")

    async def _sandbox(ctx, args):
        ran.append("sandbox.exec")
        return ToolResult(content="sandbox-out")

    async def _outline(ctx, args):
        ran.append("document.outline")
        return ToolResult(content="outline")

    registry = AgentToolRegistry()
    registry.register(ToolDefinition(
        name="retrieval.query", description="q", args_model=_QueryArgs,
        handler=_query, mode=ToolMode.MODEL_CALLABLE, concurrency_safe=True,
    ))
    registry.register(ToolDefinition(
        name="sandbox.exec", description="s", args_model=_CodeArgs,
        handler=_sandbox, mode=ToolMode.MODEL_CALLABLE, concurrency_safe=False,
    ))
    registry.register(ToolDefinition(
        name="document.outline", description="o", args_model=_QueryArgs,
        handler=_outline, mode=ToolMode.MODEL_CALLABLE, concurrency_safe=True,
    ))

    gateway = _ScriptedGateway(
        [
            {
                "text": "Làm việc. ",
                "tool_calls": (
                    {"index": 0, "id": "c1", "name": "retrieval_query", "arguments": '{"query": "x"}'},
                    {"index": 1, "id": "c2", "name": "sandbox_exec", "arguments": '{"code": "print(1)"}'},
                    {"index": 2, "id": "c3", "name": "document_outline", "arguments": "{}"},
                ),
            },
            {"text": "Xong."},
        ]
    )
    host = _CountingHost(registry, _native_resolver(gateway))
    # Policy "open": the only policy that keeps sandbox in the ToolStep
    # (doc_creative/research filter it out at the freeze point).
    run_state = _run_state(chat_mode_policy="open")
    await _run(host, run_state)

    # Pre-barrier + sandbox ran; the post-barrier call was stubbed.
    assert ran == ["retrieval.query", "sandbox.exec"]
    records = run_state.values["tool_records"]
    assert [r["name"] for r in records] == [
        "retrieval.query",
        "sandbox.exec",
        "document.outline",
    ]
    assert records[2]["status"] == "failed"


# --------------------------------------------------------------- tool history

@pytest.mark.anyio
async def test_free_loop_turn_records_sanitized_tool_records():
    long_query = "x" * 1000
    gateway = _ScriptedGateway(
        [
            {
                "text": "Tra cứu. ",
                "tool_calls": (
                    {
                        "index": 0,
                        "id": "call-9",
                        "name": "retrieval_query",
                        "arguments": '{"query": "' + long_query + '", "_secret": "nope"}',
                    },
                ),
            },
            {"text": "Xong."},
        ]
    )
    registry, _calls = _make_registry()
    host = _CountingHost(registry, _native_resolver(gateway))
    run_state = _run_state()
    await _run(host, run_state)

    records = run_state.values["tool_records"]
    assert len(records) == 1
    record = records[0]
    assert record["call_id"] == "call-9"
    assert record["name"] == "retrieval.query"
    assert record["status"] == "completed"
    assert record["result_summary"] == "hit-result"
    # Sanitized like the registry audit summary: private keys stripped,
    # long strings truncated — never the raw args dump.
    assert "_secret" not in record["args"]
    assert len(record["args"]["query"]) <= 300


def test_projector_rebuilds_tool_pairs_for_native_route_only():
    registry, _ = _make_registry()
    history = [
        {"role": "user", "content": "Hỏi trước"},
        {
            "role": "assistant",
            "content": "Đáp án trước",
            "tool_records": [
                {
                    "call_id": "call-1",
                    "name": "retrieval.query",
                    "args": {"query": "nghỉ phép"},
                    "result_summary": "hit-result",
                    "status": "completed",
                }
            ],
        },
    ]

    _events, _branch = _events_from_history(history)
    native = project_messages_from_events(
        _events, registry=registry, native_supported=True, branch_message_ids=_branch
    )
    ai = [m for m in native if isinstance(m, AIMessage)]
    tools = [m for m in native if isinstance(m, ToolMessage)]
    assert len(ai) == 1 and ai[0].content == "Đáp án trước"
    assert ai[0].tool_calls[0]["id"] == "call-1"
    assert ai[0].tool_calls[0]["name"] == "retrieval_query"
    assert len(tools) == 1
    assert tools[0].tool_call_id == "call-1"
    assert tools[0].content == "hit-result"
    assert native.index(tools[0]) == native.index(ai[0]) + 1

    legacy = project_messages_from_events(
        _events, registry=registry, native_supported=False, branch_message_ids=_branch
    )
    assert not any(isinstance(m, ToolMessage) for m in legacy)
    assert [m.content for m in legacy if isinstance(m, AIMessage)] == ["Đáp án trước"]


def test_preparer_extracts_tool_records_only_when_present():
    with_records = SimpleNamespace(
        role=MessageRole.ASSISTANT,
        metadata_={
            "tool_records": [
                {"call_id": "c1", "name": "retrieval.query", "args": {"query": "x"},
                 "result_summary": "r", "status": "completed"},
                {"bogus": True},
            ]
        },
    )
    without = SimpleNamespace(role=MessageRole.ASSISTANT, metadata_={})
    user_msg = SimpleNamespace(role=MessageRole.USER, metadata_={"tool_records": []})

    records = ChatStreamPreparer._tool_records_metadata(with_records)
    assert records == [
        {"call_id": "c1", "name": "retrieval.query", "args": {"query": "x"},
         "result_summary": "r", "status": "completed"}
    ]
    assert ChatStreamPreparer._tool_records_metadata(without) == []
    assert ChatStreamPreparer._tool_records_metadata(user_msg) == []


def test_outcome_mark_completed_merges_tool_records_into_metadata(monkeypatch):
    captured: dict = {}

    class _FakeUow:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    fake_message = SimpleNamespace(metadata_={"keep": 1})

    class _MessagesRepo:
        def get(self, _id):
            return fake_message

        def update(self, message, values):
            captured["message_values"] = values

    class _RunsRepo:
        def get(self, _id):
            return None

        def update(self, run, values):
            captured["run_values"] = values

    fake_uow = SimpleNamespace(
        chat_messages=_MessagesRepo(),
        chat_stream_runs=_RunsRepo(),
        sac_tasks=None,
    )
    monkeypatch.setattr(
        "app.services.chat.outcome.UnitOfWork", lambda db: _FakeUow()
    )
    # _FakeUow.__enter__ must yield the repos object.
    monkeypatch.setattr(_FakeUow, "__enter__", lambda self: fake_uow)

    handler = ChatStreamOutcomeHandler.__new__(ChatStreamOutcomeHandler)
    handler.session_factory = lambda: SimpleNamespace(close=lambda: None)
    prepared = SimpleNamespace(
        run_id=uuid.uuid4(),
        assistant_message_id=uuid.uuid4(),
        session_id=uuid.uuid4(),
        user_id=uuid.uuid4(),
        sac_task_id=uuid.uuid4(),
    )
    handler.mark_completed(
        prepared,
        "Đáp án",
        10,
        5,
        0.0,
        None,
        extra_metadata={"tool_records": [{"call_id": "c1", "name": "retrieval.query"}]},
    )
    metadata = captured["message_values"]["metadata_"]
    assert metadata["keep"] == 1
    assert metadata["tool_records"] == [{"call_id": "c1", "name": "retrieval.query"}]
    assert captured["message_values"]["content"] == "Đáp án"


# --------------------------------------------------------------- scope policy filter

def _make_registry_with_extras():
    registry, calls = _make_registry()

    async def _ok(ctx, args):
        return ToolResult(content="ok-result")

    registry.register(ToolDefinition(
        name="sandbox.exec", description="Run code.", args_model=_CodeArgs,
        handler=_ok, mode=ToolMode.MODEL_CALLABLE, concurrency_safe=False,
    ))
    for name in ("web.search", "web.fetch"):
        registry.register(ToolDefinition(
            name=name, description="Web.", args_model=_QueryArgs,
            handler=_ok, mode=ToolMode.MODEL_CALLABLE, concurrency_safe=True,
        ))
    return registry, calls


@pytest.fixture
def _web_ready(monkeypatch):
    monkeypatch.setattr(
        "app.services.agent.runtime.loop.readiness_flags",
        lambda: {"has_skills": False, "has_web": True},
    )


@pytest.mark.anyio
async def test_free_loop_doc_creative_filters_sandbox_and_web_schemas(_web_ready):
    gateway = _ScriptedGateway([{"text": "Đã hiểu."}])
    registry, _calls = _make_registry_with_extras()
    host = _CountingHost(registry, _native_resolver(gateway))
    await _run(host, _run_state(chat_mode_policy="doc_creative"))

    names = [t["function"]["name"] for t in gateway.captured_tools[0]]
    assert "sandbox_exec" not in names
    assert "web_search" not in names
    assert "web_fetch" not in names
    assert "retrieval_query" in names
    # Non-open policy also prepends the scope system message.
    system_texts = [
        str(m.content) for m in gateway.captured_messages[0]
        if isinstance(m, SystemMessage)
    ]
    assert any("[Phạm vi project]" in t for t in system_texts)


@pytest.mark.anyio
async def test_free_loop_research_keeps_web_search_only(_web_ready):
    gateway = _ScriptedGateway([{"text": "Đã hiểu."}])
    registry, _calls = _make_registry_with_extras()
    host = _CountingHost(registry, _native_resolver(gateway))
    await _run(host, _run_state(chat_mode_policy="research"))

    names = [t["function"]["name"] for t in gateway.captured_tools[0]]
    assert "web_search" in names
    assert "web_fetch" not in names
    assert "sandbox_exec" not in names
    system_texts = [
        str(m.content) for m in gateway.captured_messages[0]
        if isinstance(m, SystemMessage)
    ]
    assert any("nghiên cứu web" in t for t in system_texts)


@pytest.mark.anyio
async def test_free_loop_open_keeps_schemas_and_no_scope_message(_web_ready):
    gateway = _ScriptedGateway([{"text": "Đã hiểu."}])
    registry, _calls = _make_registry_with_extras()
    host = _CountingHost(registry, _native_resolver(gateway))
    await _run(host, _run_state(chat_mode_policy="open"))

    names = [t["function"]["name"] for t in gateway.captured_tools[0]]
    assert "sandbox_exec" in names
    assert "web_search" in names
    assert "web_fetch" in names
    system_texts = [
        str(m.content) for m in gateway.captured_messages[0]
        if isinstance(m, SystemMessage)
    ]
    assert not any("[Phạm vi project]" in t for t in system_texts)


@pytest.mark.anyio
async def test_free_loop_missing_policy_defaults_to_doc_creative(_web_ready):
    gateway = _ScriptedGateway([{"text": "Đã hiểu."}])
    registry, _calls = _make_registry_with_extras()
    host = _CountingHost(registry, _native_resolver(gateway))
    # Legacy run state without a resolved policy: bounded default.
    await _run(host, _run_state())

    names = [t["function"]["name"] for t in gateway.captured_tools[0]]
    assert "sandbox_exec" not in names
    assert "web_search" not in names
    assert "web_fetch" not in names


def test_filter_free_loop_tools_unit():
    from app.services.agent.runtime.loop import filter_free_loop_tools

    mounted = ["retrieval.query", "sandbox.exec", "web.search", "web.fetch"]
    assert filter_free_loop_tools(mounted, "open") == mounted
    assert filter_free_loop_tools(mounted, "research") == [
        "retrieval.query", "web.search",
    ]
    assert filter_free_loop_tools(mounted, "doc_creative") == ["retrieval.query"]


def test_normal_mode_display_name_is_tai_lieu():
    definition = build_default_mode_registry(["normal"]).get("normal")
    assert definition.id == AgentMode.NORMAL
    assert definition.display_name == "Tài liệu"


# --------------------------------------------------------------- (§1) native streaming

@pytest.mark.anyio
async def test_free_loop_native_streams_chunks_before_tool_without_duplicate():
    bus = StreamBus(run_id="streaming-test")
    executed_at_seq: list[int] = []

    def _on_call():
        executed_at_seq.append(bus.last_seq)

    gateway = _ScriptedGateway(
        [
            {
                "chunks": ["Tôi sẽ ", "tra cứu. "],
                "tool_calls": (_TOOL_CALL,),
            },
            {"chunks": ["Kết quả: ", "12 ngày."]},
        ]
    )
    registry, calls = _make_registry(on_call=_on_call)
    host = _CountingHost(registry, _native_resolver(gateway))
    run_state = _run_state()
    events = await _run(host, run_state, bus=bus)

    assert calls == [{"query": "nghỉ phép"}]
    assert len(executed_at_seq) == 1
    deltas = [e for e in events if e.type == "message.delta"]
    # Exactly one delta per streamed chunk — nothing re-emitted at round end.
    assert [e.payload["content"] for e in deltas] == [
        "Tôi sẽ ",
        "tra cứu. ",
        "Kết quả: ",
        "12 ngày.",
    ]
    # Both narration chunks were published before the tool executed.
    narration = [e for e in deltas if e.seq <= executed_at_seq[0]]
    assert "".join(e.payload["content"] for e in narration) == "Tôi sẽ tra cứu. "
    assert "".join(e.payload["content"] for e in deltas) == (
        "Tôi sẽ tra cứu. Kết quả: 12 ngày."
    )
    assert run_state.values["final_answer"] == "Tôi sẽ tra cứu. Kết quả: 12 ngày."
    # Frozen wire order for this turn (persisted via outcome extra_metadata).
    assert run_state.values["tool_order"] == ["retrieval_query"]


@pytest.mark.anyio
async def test_free_loop_native_plain_finish_streams_each_chunk():
    gateway = _ScriptedGateway([{"chunks": ["Xin ", "chào", " bạn."]}])
    registry, calls = _make_registry()
    host = _CountingHost(registry, _native_resolver(gateway))
    run_state = _run_state()
    events = await _run(host, run_state)

    assert calls == []
    deltas = [e.payload["content"] for e in events if e.type == "message.delta"]
    assert deltas == ["Xin ", "chào", " bạn."]
    assert run_state.values["final_answer"] == "Xin chào bạn."


@pytest.mark.anyio
async def test_free_loop_non_native_chunked_json_action_never_streams():
    gateway = _ScriptedGatewayNoNative(
        [
            {
                "chunks": [
                    '{"tool": "retrieval.query", ',
                    '"args": {"query": "nghỉ phép"}}',
                ]
            },
            {"chunks": ["Đáp án ", "plain."]},
        ]
    )
    registry, calls = _make_registry()
    host = _CountingHost(registry, _legacy_resolver(gateway))
    run_state = _run_state()
    events = await _run(host, run_state)

    assert calls == [{"query": "nghỉ phép"}]
    deltas = [e.payload["content"] for e in events if e.type == "message.delta"]
    # Buffered behaviour preserved: the JSON action text never leaks;
    # only the plain finish round is emitted (once, at round end).
    assert deltas == ["Đáp án plain."]
    assert run_state.values["final_answer"] == "Đáp án plain."


# --------------------------------------------------------------- (§2a) record cap

@pytest.mark.anyio
async def test_free_loop_tool_record_result_capped_at_4000():
    async def _long(ctx, args):
        return ToolResult(content="y" * 5000)

    gateway = _ScriptedGateway(
        [
            {"text": "Tra cứu. ", "tool_calls": (_TOOL_CALL,)},
            {"text": "Xong."},
        ]
    )
    registry, _calls = _make_registry(handler=_long)
    host = _CountingHost(registry, _native_resolver(gateway))
    run_state = _run_state()
    await _run(host, run_state)

    record = run_state.values["tool_records"][0]
    assert record["result_summary"] == "y" * 4000
    assert len(record["result_summary"]) == 4000


def test_preparer_tool_order_metadata_only_when_present():
    with_order = SimpleNamespace(
        role=MessageRole.ASSISTANT,
        metadata_={"tool_order": ["web_search", "retrieval_query", "web_search"]},
    )
    without = SimpleNamespace(role=MessageRole.ASSISTANT, metadata_={})
    user_msg = SimpleNamespace(
        role=MessageRole.USER, metadata_={"tool_order": ["retrieval_query"]}
    )
    assert ChatStreamPreparer._tool_order_metadata(with_order) == [
        "web_search",
        "retrieval_query",
    ]
    assert ChatStreamPreparer._tool_order_metadata(without) == []
    assert ChatStreamPreparer._tool_order_metadata(user_msg) == []


def test_outcome_mark_cancelled_merges_extra_metadata(monkeypatch):
    captured: dict = {}

    class _FakeUow:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    fake_message = SimpleNamespace(metadata_={"keep": 1})

    class _MessagesRepo:
        def get(self, _id):
            return fake_message

        def update(self, message, values):
            captured["message_values"] = values

    class _RunsRepo:
        def get(self, _id):
            return None

        def update(self, run, values):
            captured["run_values"] = values

    fake_uow = SimpleNamespace(
        chat_messages=_MessagesRepo(),
        chat_stream_runs=_RunsRepo(),
        sac_tasks=None,
    )
    monkeypatch.setattr("app.services.chat.outcome.UnitOfWork", lambda db: _FakeUow())
    monkeypatch.setattr(_FakeUow, "__enter__", lambda self: fake_uow)
    monkeypatch.setattr("app.core.audit.log_audit_event", lambda **_kw: None)

    handler = ChatStreamOutcomeHandler.__new__(ChatStreamOutcomeHandler)
    handler.session_factory = lambda: SimpleNamespace(close=lambda: None)
    prepared = SimpleNamespace(
        run_id=uuid.uuid4(),
        assistant_message_id=uuid.uuid4(),
        session_id=uuid.uuid4(),
        user_id=uuid.uuid4(),
        project_id=uuid.uuid4(),
        sac_task_id=uuid.uuid4(),
    )
    handler.mark_cancelled(
        prepared,
        "Đáp án dở dang",
        0.0,
        extra_metadata={
            "tool_records": [{"call_id": "c1", "name": "retrieval.query"}],
            "tool_order": ["retrieval_query"],
        },
    )
    metadata = captured["message_values"]["metadata_"]
    assert metadata["keep"] == 1
    assert metadata["tool_records"] == [{"call_id": "c1", "name": "retrieval.query"}]
    assert metadata["tool_order"] == ["retrieval_query"]
    assert captured["message_values"]["content"] == "Đáp án dở dang"


# --------------------------------------------------------------- (§2b) interrupted anchor

def test_preparer_anchor_spliced_chronologically_for_chat_only():
    from app.shared.enums import MessageStatus

    session_id = uuid.uuid4()

    class _ScalarResult:
        def __init__(self, value):
            self.value = value

        def scalar_one_or_none(self):
            return self.value

    class _BranchSession:
        def __init__(self, messages):
            self.messages = {m.id: m for m in messages}

        def execute(self, statement):
            params = statement.compile().params
            message_id = next(
                (v for v in params.values() if v in self.messages), None
            )
            message = self.messages.get(message_id)
            if message is None or message.session_id != session_id or message.is_deleted:
                return _ScalarResult(None)
            return _ScalarResult(message)

    def _msg(role, content, parent_id=None, status=MessageStatus.COMPLETED, metadata_=None):
        return SimpleNamespace(
            id=uuid.uuid4(),
            session_id=session_id,
            role=role,
            content=content,
            parent_id=parent_id,
            status=status,
            is_deleted=False,
            metadata_=metadata_ or {},
        )

    user1 = _msg(MessageRole.USER, "Q1")
    asst1 = _msg(
        MessageRole.ASSISTANT,
        "A1",
        user1.id,
        metadata_={"tool_order": ["retrieval_query"]},
    )
    user2 = _msg(MessageRole.USER, "Q2", asst1.id)
    asst2_failed = _msg(
        MessageRole.ASSISTANT,
        "Đáp án dở dang",
        user2.id,
        status=MessageStatus.FAILED,
        metadata_={
            "tool_records": [
                {
                    "call_id": "call-9",
                    "name": "retrieval.query",
                    "args": {"query": "nghỉ phép"},
                    "result_summary": "hit-result",
                    "status": "completed",
                }
            ],
            "tool_order": ["retrieval_query"],
        },
    )
    user3 = _msg(MessageRole.USER, "Q3", asst2_failed.id)
    asst3 = _msg(MessageRole.ASSISTANT, "A3", user3.id)

    db = _BranchSession([user1, asst1, user2, asst2_failed, user3, asst3])
    preparer = ChatStreamPreparer(db)

    # Flag off (grounded modes): COMPLETED-only history, no anchor.
    _messages_off, history_off = preparer.build_conversation_context(
        session_id, "Q4", asst3.id
    )
    assert [e["content"] for e in history_off] == ["Q1", "A1", "Q2", "Q3", "A3"]
    assert not any(e.get("_interrupted") for e in history_off)

    # Flag on (chat stream path): anchor spliced right after its user
    # turn (chronological), provider messages untouched.
    messages_on, history_on = preparer.build_conversation_context(
        session_id,
        "Q4",
        asst3.id,
        include_interrupted_assistant_anchor=True,
    )
    assert [e["content"] for e in history_on] == [
        "Q1",
        "A1",
        "Q2",
        "Đáp án dở dang",
        "Q3",
        "A3",
    ]
    anchor_entry = history_on[3]
    assert anchor_entry["_interrupted"] is True
    assert anchor_entry["tool_records"][0]["call_id"] == "call-9"
    assert anchor_entry["tool_order"] == ["retrieval_query"]
    # Completed entries carry their stored tool_order too.
    assert history_on[1]["tool_order"] == ["retrieval_query"]
    # Provider messages stay COMPLETED-only (anchor is history_context-only).
    assert "Đáp án dở dang" not in [m["content"] for m in messages_on]

    # Projector rebuilds the anchor's tool pair like an ordinary entry.
    registry, _ = _make_registry()
    _events, _branch = _events_from_history(history_on)
    projected = project_messages_from_events(
        _events, registry=registry, native_supported=True, branch_message_ids=_branch
    )
    ai_msgs = [m for m in projected if isinstance(m, AIMessage)]
    anchor_ai = ai_msgs[1]  # A1, anchor, A3
    assert anchor_ai.content == "Đáp án dở dang"
    assert anchor_ai.tool_calls[0]["id"] == "call-9"
    tool_msgs = [m for m in projected if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 1
    assert projected.index(tool_msgs[0]) == projected.index(anchor_ai) + 1


# --------------------------------------------------------------- (§3a) tool order stability

def _make_registry_three_tools():
    async def _ok(ctx, args):
        return ToolResult(content="ok-result")

    registry, _calls = _make_registry(handler=_ok)
    for name in ("document.outline", "web.search"):
        registry.register(
            ToolDefinition(
                name=name,
                description="Tool.",
                args_model=_QueryArgs,
                handler=_ok,
                mode=ToolMode.MODEL_CALLABLE,
                concurrency_safe=True,
            )
        )
    return registry


@pytest.mark.anyio
async def test_free_loop_reorders_schemas_by_prior_tool_order(_web_ready):
    # Compose order is [retrieval_query, document_outline, web_search];
    # prior turn froze [document_outline, retrieval_query].
    gateway = _ScriptedGateway([{"text": "Đã hiểu."}])
    registry = _make_registry_three_tools()
    host = _CountingHost(registry, _native_resolver(gateway))
    run_state = _run_state(
        # research keeps web.search (doc_creative would filter it out
        # before reordering — that case is covered separately below).
        chat_mode_policy="research",
        conversation_history=[
            {"role": "user", "content": "Hỏi trước"},
            {
                "role": "assistant",
                "content": "Đáp án trước",
                "tool_order": ["document_outline", "retrieval_query"],
            },
        ],
    )
    await _run(host, run_state)

    names = [t["function"]["name"] for t in gateway.captured_tools[0]]
    assert names == ["document_outline", "retrieval_query", "web_search"]
    assert run_state.values["tool_order"] == [
        "document_outline",
        "retrieval_query",
        "web_search",
    ]


@pytest.mark.anyio
async def test_free_loop_prior_tool_order_never_resurrects_policy_excluded_tool(_web_ready):
    gateway = _ScriptedGateway([{"text": "Đã hiểu."}])
    registry = _make_registry_three_tools()
    host = _CountingHost(registry, _native_resolver(gateway))
    run_state = _run_state(
        chat_mode_policy="doc_creative",
        conversation_history=[
            {
                "role": "assistant",
                "content": "Đáp án trước",
                "tool_order": [
                    "web_search",
                    "retrieval_query",
                    "document_outline",
                ],
            },
        ],
    )
    await _run(host, run_state)

    names = [t["function"]["name"] for t in gateway.captured_tools[0]]
    # doc_creative excludes web.search; policy filtering runs before the
    # prior-order reorder, so web_search never reappears.
    assert names == ["retrieval_query", "document_outline"]
    assert "web_search" not in run_state.values["tool_order"]


# --------------------------------------------------------------- session events v1

def _session_event_types(run_state):
    return [e["event_type"] for e in run_state.values["session_events"]]


@pytest.mark.anyio
async def test_free_loop_session_events_tool_turn_order():
    gateway = _ScriptedGateway(
        [
            {"text": "Tôi sẽ tra cứu quy định. ", "tool_calls": (_TOOL_CALL,)},
            {"text": "Kết quả: nghỉ 12 ngày."},
        ]
    )
    registry, _calls = _make_registry()
    host = _CountingHost(registry, _native_resolver(gateway))
    run_state = _run_state()
    await _run(host, run_state)

    events = run_state.values["session_events"]
    types = _session_event_types(run_state)
    # Frozen ToolStep first, then the round's tool pair, then the round
    # summary closes (appended at round end with statuses known), then the
    # finish round.
    assert types == [
        "loop.tool_step_frozen",
        "tool.call",
        "tool.result",
        "loop.round",
        "loop.round",
    ]
    frozen = events[0]["payload"]
    assert "retrieval_query" in frozen["mounted"]
    assert "sandbox.exec" in frozen["excluded_by_policy"]
    assert frozen["native_supported"] is True
    assert frozen["chat_mode_policy"] == "doc_creative"
    assert frozen["tool_order"] == ["retrieval_query"]

    assert events[1]["payload"]["name"] == "retrieval.query"
    assert events[1]["payload"]["call_id"] == "call-1"
    assert events[2]["payload"]["status"] == "completed"
    assert events[2]["payload"]["result_summary"] == "hit-result"

    round1 = events[3]["payload"]
    assert round1["round"] == 1
    assert round1["kind"] == "narration"
    assert round1["native"] is True
    assert round1["text_chars"] > 0
    assert round1["duration_ms"] >= 0
    assert round1["tool_calls"] == [
        {"call_id": "call-1", "name": "retrieval.query", "status": "completed"}
    ]
    round2 = events[4]["payload"]
    assert round2["round"] == 2
    assert round2["kind"] == "finish"
    assert round2["tool_calls"] == []


@pytest.mark.anyio
async def test_free_loop_session_events_no_tools_single_finish_round():
    gateway = _ScriptedGateway([{"text": "Xin chào."}])
    registry, _calls = _make_registry()
    host = _CountingHost(registry, _native_resolver(gateway))
    run_state = _run_state()
    await _run(host, run_state)

    events = run_state.values["session_events"]
    assert _session_event_types(run_state) == [
        "loop.tool_step_frozen",
        "loop.round",
    ]
    assert events[1]["payload"]["kind"] == "finish"
    assert events[1]["payload"]["round"] == 1


@pytest.mark.anyio
async def test_free_loop_session_events_settlement_and_forced_order():
    chat_def = build_default_mode_registry(["normal", "chat"]).get("chat")
    small = replace(
        chat_def,
        budget_profile=BudgetProfile(max_turns=1, tool_call_budget_per_run=10),
    )
    snapshot = ModeSnapshot.from_definition(small, source="test")

    tool_round = {"text": "Vẫn cần tra thêm. ", "tool_calls": (_TOOL_CALL,)}
    gateway = _ScriptedGateway(
        [
            dict(tool_round),
            dict(tool_round),
            dict(tool_round),
            dict(tool_round),
            {"text": "Đáp án chốt.", "tool_calls": (_TOOL_CALL,)},
        ]
    )
    registry, _calls = _make_registry()
    host = _CountingHost(registry, _native_resolver(gateway))
    run_state = _run_state(snapshot=snapshot)
    await _run(host, run_state)

    events = run_state.values["session_events"]
    types = _session_event_types(run_state)
    assert types.count("loop.settlement_entered") == 1
    assert types.count("loop.forced_finish") == 1

    rounds = [e["payload"] for e in events if e["event_type"] == "loop.round"]
    assert [r["kind"] for r in rounds] == [
        "narration",
        "settlement",
        "settlement",
        "settlement",
        "forced_finish",
    ]
    # settlement_entered right after the triggering (first) round closes;
    # forced_finish before the forced round's own loop.round.
    settlement_idx = types.index("loop.settlement_entered")
    assert events[settlement_idx]["payload"]["reason"] == "rounds"
    first_round_idx = types.index("loop.round")
    second_round_idx = types.index("loop.round", first_round_idx + 1)
    assert first_round_idx < settlement_idx < second_round_idx
    forced_idx = types.index("loop.forced_finish")
    assert forced_idx < len(types) - 1
    assert types[-1] == "loop.round"
    assert rounds[-1]["tool_calls"] == []
