"""Lát E: native multi-turn continuation, tool-pair replay, facet fast-path.

Fakes follow the ``tests/test_native_loop.py`` khuôn (scripted host over
``AgentLoopRunner`` + ``AgentRunState``), with the reasoner of the
continuation test delegating to the real ``run_tool_calling_turn``
against a two-turn fake gateway.
"""
from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from app.config.settings import settings
from app.schemas.dto.source import EvidenceRecord
from app.services.agent.facet_tracker import FacetTracker
from app.services.agent.runtime.loop import AgentLoopRunner
from app.services.agent.runtime.state import AgentRunState, RunIdentity
from app.services.agent.runtime.stream_bus import StreamBus
from app.services.agent.tools.catalog import build_default_registry
from app.services.agent.tools.contract import ToolDefinition, ToolResult
from app.services.agent.tools.tool_calling import run_tool_calling_turn


class _AuditFake:
    rows = []

    @staticmethod
    async def record_start(**kwargs):
        row = {"id": uuid.uuid4(), **kwargs, "status": "started"}
        _AuditFake.rows.append(row)
        return row["id"]

    @staticmethod
    async def settle(call_id, **kwargs):
        for row in _AuditFake.rows:
            if row["id"] == call_id:
                row.update(kwargs)
        return True


@pytest.fixture(autouse=True)
def _fake_audit(monkeypatch):
    _AuditFake.rows = []
    monkeypatch.setattr(
        "app.services.agent.tools.registry.ToolCallAuditService", _AuditFake
    )


def _record(index: int, *, suffix: str) -> EvidenceRecord:
    return EvidenceRecord(
        evidence_id="cit-" + suffix * 24,
        evidence_index=index,
        document_id=uuid.uuid4(),
        chunk_id=uuid.uuid4(),
        source_digest="b" * 64,
        page_index=0,
        page_number=1,
        parser_signature="test-parser",
        preview_url="/preview",
    )


def _hit(record: EvidenceRecord) -> dict:
    return {
        "id": record.evidence_id,
        "title": "policy.pdf",
        "content": "validated content",
        "score": 0.9,
        "metadata": {
            "document_id": str(record.document_id),
            "chunk_id": str(record.chunk_id),
            "source_digest": record.source_digest,
            "page_index": record.page_index,
            "page_number": record.page_number,
            "crop": None,
            "parser_signature": record.parser_signature,
        },
    }


def _run_state(*, max_turns: int = 10, language: str = "en") -> AgentRunState:
    run_id = uuid.uuid4()
    identity = RunIdentity(
        run_id=run_id,
        task_id=run_id,
        user_id=uuid.uuid4(),
        project_id=uuid.uuid4(),
        response_language=language,
        directive="What does the policy say about leave?",
    )
    values = {
        "task_id": str(run_id),
        "directive": identity.directive,
        "user_id": str(identity.user_id),
        "project_id": str(identity.project_id),
        "messages": [],
        "conversation_history": [],
        "history_evidence": [],
        "history_reuse_approved": False,
        "turns": [],
        "turn_summaries": [],
        "current_turn": 0,
        "max_turns": max_turns,
        "state_dir": "",
        "evidence_dir": "",
        "state_files": [],
        "selected_evidence": [],
        "selected_evidence_run_id": None,
        "selected_evidence_turn": None,
        "retrieval_artifact_status": "not_run",
        "artifact_recovery_count": 0,
        "artifact_recovery_required": False,
        "artifact_recovery_attempted": False,
        "last_failed_code": None,
        "evidence_reuse_approved": False,
        "execution_status": None,
        "coverage_score": 0.0,
        "confidence_score": 0.0,
        "stagnation_counter": 0,
        "low_retrieval_counter": 0,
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
    }
    return AgentRunState.from_initial_values(identity, values)


async def _run(host, run_state: AgentRunState):
    bus = StreamBus(run_id=str(run_state.identity.run_id))
    runner = AgentLoopRunner(host=host, bus=bus)
    result = await runner.run(run_state, config={"configurable": {}})
    events = [event async for event in bus.subscribe(from_seq=0)]
    return result, events


# --------------------------------------------------------------------------
# (a) two-turn native gateway: turn 1 calls a tool, turn 2 sees the
#     assistant tool_calls + ToolMessage pair and finishes with done.
# --------------------------------------------------------------------------
class _TwoTurnNativeGateway:
    """Native-capable fake: ``complete`` advertises the tools= channel."""

    def __init__(self):
        self.captured: list[list] = []

    async def complete(self, prepared, messages, tools=None):
        raise NotImplementedError

    async def stream(self, prepared, messages):
        self.captured.append(list(messages))
        if len(self.captured) == 1:
            yield SimpleNamespace(
                delta_text="",
                tool_calls=(
                    {
                        "index": 0,
                        "id": "call-1",
                        "name": "retrieval_query",
                        "arguments": '{"query": "leave policy"}',
                    },
                ),
            )
        else:
            yield SimpleNamespace(delta_text='{"done": true}', tool_calls=())


class _FakePrepared:
    provider = "fake"
    model = "fake-model"


class _NativeContinuationHost:
    def __init__(self, gateway, registry, evidence_sink):
        self.gateway = gateway
        self.registry = registry
        self.evidence_sink = evidence_sink
        self.calls: dict[str, int] = {}
        self.record = _record(1, suffix="a")

    def _count(self, name: str) -> int:
        self.calls[name] = self.calls.get(name, 0) + 1
        return self.calls[name]

    async def planner(self, state, config=None):
        self._count("planner")
        return {"messages": [SystemMessage(content="sys")]}

    async def reasoner(self, state, config=None):
        self._count("reasoner")
        return await run_tool_calling_turn(
            state,
            config,
            registry=self.registry,
            gateway_resolver=lambda cfg, caller, tools=None: (
                self.gateway,
                _FakePrepared(),
            ),
        )

    async def executor(self, state, config=None):
        self._count("executor")
        return {}

    async def execution_validator(self, state, config=None):
        self._count("execution_validator")
        return {}

    async def observer(self, state, config=None):
        self._count("observer")
        return {"is_complete": True, "stop_reason": "completed"}

    async def finalizer(self, state, config=None):
        self._count("finalizer")
        evidence_text = self.evidence_sink[0] if self.evidence_sink else ""
        return {
            "final_answer": f"From turn-1 evidence ({evidence_text}) answered [1]",
            "selected_evidence": [_hit(self.record)],
            "selected_evidence_run_id": str(state.get("task_id")),
            "selected_evidence_turn": state.get("current_turn", 0),
        }

    async def citation_validator(self, state, config=None):
        self._count("citation_validator")
        return {
            "unverified_claims": None,
            "validated_evidence": [self.record],
            "final_answer": state.get("final_answer"),
        }

    async def memory_extractor(self, state, config=None):
        self._count("memory_extractor")
        return {}


@pytest.mark.anyio
async def test_native_loop_continues_second_turn_sees_tool_pair():
    evidence_sink: list[str] = []

    async def _fake_query(ctx, args):
        evidence_sink.append("turn-1 evidence content")
        return ToolResult(content="turn-1 evidence content")

    registry = build_default_registry()
    definition = registry.get("retrieval.query")
    registry.register(
        ToolDefinition(
            name=definition.name,
            description=definition.description,
            args_model=definition.args_model,
            handler=_fake_query,
            concurrency_safe=True,
        )
    )
    gateway = _TwoTurnNativeGateway()
    host = _NativeContinuationHost(gateway, registry, evidence_sink)

    result, _events = await _run(host, _run_state())

    # Loop ran both native turns; the sandbox steps never fired.
    assert host.calls["reasoner"] == 2
    assert host.calls.get("executor", 0) == 0
    assert host.calls.get("execution_validator", 0) == 0
    assert host.calls.get("observer", 0) == 0
    assert len(gateway.captured) == 2

    # Turn 1 went out in the legacy shape: system + Human only.
    turn1 = gateway.captured[0]
    assert isinstance(turn1[0], SystemMessage)
    assert isinstance(turn1[1], HumanMessage)
    assert len(turn1) == 2

    # Turn 2 received the replayed pair between system and Human.
    turn2 = gateway.captured[1]
    assert [type(m).__name__ for m in turn2] == [
        "SystemMessage",
        "HumanMessage",
        "AIMessage",
        "ToolMessage",
        "HumanMessage",
    ]
    assistant = turn2[2]
    assert assistant.tool_calls == [
        {
            "name": "retrieval_query",
            "args": {"query": "leave policy"},
            "id": "call-1",
            "type": "tool_call",
        }
    ]
    tool_message = turn2[3]
    assert tool_message.tool_call_id == "call-1"
    assert "turn-1 evidence content" in tool_message.content

    # Synthesis answered from the turn-1 tool evidence.
    assert "turn-1 evidence content" in result.synthesis.validated_final_answer


# --------------------------------------------------------------------------
# Replay selection unit coverage (through run_tool_calling_turn):
# existing pairs replay as-is; invalid orphans and plain texts are dropped;
# native-marked orphan ToolMessages get their assistant half rebuilt.
# --------------------------------------------------------------------------
class _CapturingDoneGateway:
    def __init__(self):
        self.captured: list[list] = []

    async def complete(self, prepared, messages, tools=None):
        raise NotImplementedError

    async def stream(self, prepared, messages):
        self.captured.append(list(messages))
        yield SimpleNamespace(delta_text='{"done": true}', tool_calls=())


def _replay_state(extra_messages):
    return {
        "messages": [SystemMessage(content="sys"), *extra_messages],
        "directive": "leave?",
        "project_id": str(uuid.uuid4()),
        "user_id": str(uuid.uuid4()),
        "task_id": str(uuid.uuid4()),
        "current_turn": 0,
        "turns": [],
        "selected_evidence": [],
        "history_evidence": [],
    }


@pytest.mark.anyio
async def test_replay_keeps_valid_pair_drops_orphan_and_plain_text():
    registry = build_default_registry()
    gateway = _CapturingDoneGateway()
    state = _replay_state(
        [
            ToolMessage(content="orphan", tool_call_id="orphan-1", name="retrieval_query"),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "retrieval_query",
                        "args": {"query": "x"},
                        "id": "call-9",
                        "type": "tool_call",
                    }
                ],
            ),
            ToolMessage(content="hit-9", tool_call_id="call-9", name="retrieval_query"),
            AIMessage(content="plain text from an earlier turn"),
            HumanMessage(content="earlier human turn"),
        ]
    )
    await run_tool_calling_turn(
        state, {}, registry=registry,
        gateway_resolver=lambda cfg, caller, tools=None: (gateway, _FakePrepared()),
    )
    sent = gateway.captured[0]
    assert [type(m).__name__ for m in sent] == [
        "SystemMessage",
        "HumanMessage",
        "AIMessage",
        "ToolMessage",
        "HumanMessage",
    ]
    assert sent[2].tool_calls[0]["id"] == "call-9"
    assert sent[3].tool_call_id == "call-9"
    assert "orphan" not in str(sent[3].content)


@pytest.mark.anyio
async def test_replay_rebuilds_assistant_half_for_native_orphan_results():
    registry = build_default_registry()
    gateway = _CapturingDoneGateway()
    state = _replay_state(
        [
            ToolMessage(
                content="hit-A",
                tool_call_id="call-A",
                name="retrieval_query",
                additional_kwargs={
                    "tool_call_args": {"query": "alpha"},
                    "native_tool_call": True,
                },
            ),
        ]
    )
    await run_tool_calling_turn(
        state, {}, registry=registry,
        gateway_resolver=lambda cfg, caller, tools=None: (gateway, _FakePrepared()),
    )
    sent = gateway.captured[0]
    assert [type(m).__name__ for m in sent] == [
        "SystemMessage",
        "HumanMessage",
        "AIMessage",
        "ToolMessage",
        "HumanMessage",
    ]
    assert sent[2].tool_calls == [
        {
            "name": "retrieval_query",
            "args": {"query": "alpha"},
            "id": "call-A",
            "type": "tool_call",
        }
    ]
    assert sent[3].tool_call_id == "call-A"


# --------------------------------------------------------------------------
# (b)/(c) facet fast-path.
# --------------------------------------------------------------------------
class _FacetHost:
    def __init__(self, *, seed_facets: bool):
        self.seed_facets = seed_facets
        self.calls: dict[str, int] = {}

    def _count(self, name: str) -> int:
        self.calls[name] = self.calls.get(name, 0) + 1
        return self.calls[name]

    async def planner(self, state, config=None):
        self._count("planner")
        if not self.seed_facets:
            return {}
        facets = ["alpha beta", "gamma delta"]
        return {
            "facets": facets,
            "facet_tracker_state": FacetTracker(facets).to_state(),
        }

    async def reasoner(self, state, config=None):
        self._count("reasoner")
        return {"_pending_code": None, "_tool_results": []}

    async def finalize_facets(self, state, config=None):
        self._count("finalize_facets")
        return {
            "final_answer": "alpha beta answered. gamma delta answered.",
            "validated_evidence": [],
            "citation_validation_results": [],
            "citation_overall_status": "SUPPORTED",
            "unverified_claims": None,
        }

    async def executor(self, state, config=None):
        self._count("executor")
        return {}

    async def execution_validator(self, state, config=None):
        self._count("execution_validator")
        return {}

    async def observer(self, state, config=None):
        self._count("observer")
        return {"is_complete": True, "stop_reason": "completed"}

    async def finalizer(self, state, config=None):
        self._count("finalizer")
        return {"final_answer": "legacy finalizer answer"}

    async def citation_validator(self, state, config=None):
        self._count("citation_validator")
        return {"unverified_claims": None, "validated_evidence": []}

    async def memory_extractor(self, state, config=None):
        self._count("memory_extractor")
        return {}


def _enable_facet_pipeline(monkeypatch, *, fast_path: bool):
    monkeypatch.setattr(settings, "AGENT_TOOLS_ENABLED", True)
    monkeypatch.setattr(settings, "AGENT_FACET_PIPELINE_ENABLED", True)
    monkeypatch.setattr(settings, "AGENT_FAST_PATH_ENABLED", fast_path)


@pytest.mark.anyio
async def test_fast_path_skips_reasoner_when_facets_seeded(monkeypatch):
    _enable_facet_pipeline(monkeypatch, fast_path=True)
    host = _FacetHost(seed_facets=True)
    result, _events = await _run(host, _run_state())

    assert host.calls.get("reasoner", 0) == 0
    assert host.calls["finalize_facets"] == 1
    assert result.synthesis.validated_final_answer == (
        "alpha beta answered. gamma delta answered."
    )


@pytest.mark.anyio
async def test_fast_path_off_keeps_legacy_reasoner_loop(monkeypatch):
    _enable_facet_pipeline(monkeypatch, fast_path=False)
    host = _FacetHost(seed_facets=True)
    result, _events = await _run(host, _run_state())

    assert host.calls["reasoner"] == 1
    assert host.calls["finalize_facets"] == 1
    assert result.synthesis.validated_final_answer == (
        "alpha beta answered. gamma delta answered."
    )


@pytest.mark.anyio
async def test_fast_path_without_seeded_facets_runs_reasoner(monkeypatch):
    _enable_facet_pipeline(monkeypatch, fast_path=True)
    host = _FacetHost(seed_facets=False)
    result, _events = await _run(host, _run_state())

    assert host.calls["reasoner"] == 1
    assert result.synthesis.validated_final_answer == (
        "alpha beta answered. gamma delta answered."
    )


# --------------------------------------------------------------------------
# (d) sandbox path untouched: _pending_code still drives
#     executor/execution_validator/observer exactly as before.
# --------------------------------------------------------------------------
class _SandboxHost:
    def __init__(self):
        self.calls: dict[str, int] = {}
        self.record = _record(1, suffix="a")

    def _count(self, name: str) -> int:
        self.calls[name] = self.calls.get(name, 0) + 1
        return self.calls[name]

    async def planner(self, state, config=None):
        self._count("planner")
        return {}

    async def reasoner(self, state, config=None):
        self._count("reasoner")
        return {"_pending_code": "print('x')", "messages": []}

    async def executor(self, state, config=None):
        call = self._count("executor")
        return {
            "turns": [
                {
                    "turn_number": call,
                    "generated_code": "print('x')",
                    "stdout": "x\n",
                    "stderr": "",
                    "returncode": 0,
                    "sdk_calls": 1,
                    "state_files": [],
                    "action_summary": "run code",
                    "outcome_summary": "ok",
                }
            ],
            "current_turn": call,
            "selected_evidence": [_hit(self.record)],
            "selected_evidence_run_id": str(state.get("task_id")),
            "selected_evidence_turn": call,
        }

    async def execution_validator(self, state, config=None):
        self._count("execution_validator")
        return {}

    async def observer(self, state, config=None):
        self._count("observer")
        return {"is_complete": True, "stop_reason": "completed"}

    async def finalizer(self, state, config=None):
        self._count("finalizer")
        return {"final_answer": "Sandbox answer [1]"}

    async def citation_validator(self, state, config=None):
        self._count("citation_validator")
        return {
            "unverified_claims": None,
            "validated_evidence": [self.record],
            "final_answer": state.get("final_answer"),
        }

    async def memory_extractor(self, state, config=None):
        self._count("memory_extractor")
        return {}


@pytest.mark.anyio
async def test_sandbox_pending_code_path_unchanged():
    host = _SandboxHost()
    result, _events = await _run(host, _run_state())

    assert host.calls["reasoner"] == 1
    assert host.calls["executor"] == 1
    assert host.calls["execution_validator"] == 1
    assert host.calls["observer"] == 1
    assert result.synthesis.validated_final_answer == "Sandbox answer [1]"
