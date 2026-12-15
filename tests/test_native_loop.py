"""Phase 3 contract tests: native loop semantics with a scripted host."""
from __future__ import annotations

import asyncio
import uuid

import pytest

from app.core.llm.types import LLMError, LLMFailureCode
from app.schemas.dto.source import CitationValidationResult, EvidenceRecord
from app.shared.enums import CitationValidationStatus
from app.services.agent.runtime.loop import (
    AgentLoopRunner,
    RecoverableAgentError,
    TerminalAgentError,
)
from app.services.agent.runtime.state import AgentRunState, RunIdentity
from app.services.agent.runtime.stream_bus import StreamBus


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


class ScriptedHost:
    """Step doubles mirroring the real node return shapes."""

    def __init__(
        self,
        *,
        complete_after_turns: int = 1,
        reasoner_failures: dict[int, BaseException] | None = None,
        validator_results: list[dict] | None = None,
        final_answers: list[str] | None = None,
        memory_fails: bool = False,
        collect_evidence: bool = True,
    ) -> None:
        self.complete_after_turns = complete_after_turns
        self.reasoner_failures = reasoner_failures or {}
        self.validator_results = validator_results
        self.final_answers = final_answers or ["Final answer [1] [5]"]
        self.memory_fails = memory_fails
        self.collect_evidence = collect_evidence
        self.calls: dict[str, int] = {}
        self.records = [_record(1, suffix="a"), _record(5, suffix="c")]

    def _count(self, name: str) -> int:
        self.calls[name] = self.calls.get(name, 0) + 1
        return self.calls[name]

    async def planner(self, state, config=None):
        self._count("planner")
        return {"domain_context": "ctx"}

    async def reasoner(self, state, config=None):
        call = self._count("reasoner")
        failure = self.reasoner_failures.get(call)
        if failure is not None:
            raise failure
        return {"_pending_code": "print('x')", "messages": []}

    async def executor(self, state, config=None):
        call = self._count("executor")
        turn = {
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
        result = {
            "turns": [*(state.get("turns") or []), turn],
            "turn_summaries": [
                *(state.get("turn_summaries") or []),
                {"turn": call, "action": "run code", "outcome": "ok"},
            ],
            "current_turn": call,
            "execution_status": "completed",
            "state_files": [],
        }
        if self.collect_evidence:
            result["selected_evidence"] = [_hit(r) for r in self.records]
            result["selected_evidence_run_id"] = state.get("task_id")
            result["selected_evidence_turn"] = call
            result["retrieval_artifact_status"] = "loaded"
        return result

    async def execution_validator(self, state, config=None):
        self._count("execution_validator")
        return {}

    async def observer(self, state, config=None):
        call = self._count("observer")
        if call >= self.complete_after_turns:
            return {"is_complete": True, "stop_reason": "completed"}
        return {"is_complete": False, "stop_reason": None}

    async def finalizer(self, state, config=None):
        call = self._count("finalizer")
        answer = self.final_answers[min(call - 1, len(self.final_answers) - 1)]
        return {"final_answer": answer}

    async def citation_validator(self, state, config=None):
        call = self._count("citation_validator")
        if self.validator_results is not None:
            result = dict(self.validator_results[min(call - 1, len(self.validator_results) - 1)])
            result.setdefault("final_answer", state.get("final_answer"))
            return result
        return {
            "unverified_claims": None,
            "validated_evidence": list(self.records),
            "final_answer": state.get("final_answer"),
        }

    async def memory_extractor(self, state, config=None):
        self._count("memory_extractor")
        if self.memory_fails:
            raise RuntimeError("memory backend down")
        return {}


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


async def _run(host: ScriptedHost, run_state: AgentRunState, *, memory_timeout_s: float = 10.0):
    bus = StreamBus(run_id=str(run_state.identity.run_id))
    runner = AgentLoopRunner(host=host, bus=bus, memory_timeout_s=memory_timeout_s)
    result = await runner.run(run_state, config={"configurable": {}})
    events = [event async for event in bus.subscribe(from_seq=0)]
    return result, events


@pytest.mark.anyio
async def test_happy_path_keeps_original_evidence_indexes_and_emits_delta_last():
    host = ScriptedHost()
    result, events = await _run(host, _run_state())

    assert result.synthesis.validated_final_answer == "Final answer [1] [5]"
    assert "message.delta" in [e.type for e in events]
    delta = next(e for e in events if e.type == "message.delta")
    retrieval_indexes = [
        e.payload["evidence_index"]
        for e in events
        if e.type == "agent.retrieval" and not e.payload.get("preview")
    ]
    # Original service indexes preserved (gap [1], [5]) — never renumbered.
    assert retrieval_indexes == [1, 5]
    # Pre-validation previews are emitted first and never register indexes.
    preview_indexes = [
        e.payload["evidence_index"]
        for e in events
        if e.type == "agent.retrieval" and e.payload.get("preview")
    ]
    assert preview_indexes and all(index == 0 for index in preview_indexes)
    assert delta.payload["content"] == "Final answer [1] [5]"
    # Delta published only after citations validated.
    types = [e.type for e in events]
    validated_at = max(
        i for i, t in enumerate(types)
        if t == "agent.validating_citations"
    )
    assert types.index("message.delta") > validated_at
    assert host.calls["memory_extractor"] == 1


@pytest.mark.anyio
async def test_max_turns_bounds_the_search_loop():
    host = ScriptedHost(complete_after_turns=99)
    result, _events = await _run(host, _run_state(max_turns=3))
    assert host.calls["reasoner"] == 3
    assert result.search.current_turn == 3


@pytest.mark.anyio
async def test_stagnation_stop_ends_search_early():
    class StagnatingHost(ScriptedHost):
        async def observer(self, state, config=None):
            call = self._count("observer")
            if state.get("current_turn", 0) >= 2:
                return {"is_complete": True, "stop_reason": "stagnated"}
            return {"is_complete": False, "stop_reason": None}

    host = StagnatingHost(complete_after_turns=99)
    result, _events = await _run(host, _run_state(max_turns=10))
    assert host.calls["reasoner"] == 2
    assert result.values.get("stop_reason") == "stagnated"


@pytest.mark.anyio
async def test_llm_error_on_turn_one_is_recoverable():
    host = ScriptedHost(
        reasoner_failures={1: LLMError(LLMFailureCode.RATE_LIMITED, "429")}
    )
    with pytest.raises(RecoverableAgentError):
        await _run(host, _run_state())


@pytest.mark.anyio
async def test_llm_error_after_evidence_degrades_to_synthesis():
    host = ScriptedHost(
        complete_after_turns=99,
        reasoner_failures={2: LLMError(LLMFailureCode.SERVER_ERROR, "503")},
    )
    result, _events = await _run(host, _run_state())
    assert result.search.degraded is True
    assert host.calls["finalizer"] == 1
    assert result.synthesis.validated_final_answer == "Final answer [1] [5]"


@pytest.mark.anyio
async def test_llm_error_without_evidence_on_later_turn_is_terminal():
    host = ScriptedHost(
        complete_after_turns=99,
        collect_evidence=False,
        reasoner_failures={2: LLMError(LLMFailureCode.SERVER_ERROR, "503")},
    )
    with pytest.raises(TerminalAgentError):
        await _run(host, _run_state())


@pytest.mark.anyio
async def test_citation_retry_twice_then_partial_answer_is_accepted():
    records = [_record(1, suffix="a")]
    host = ScriptedHost(
        final_answers=["Draft [1]", "Partial [1]"],
        validator_results=[
            {"unverified_claims": ["1"]},
            {
                "unverified_claims": ["1"],
                "validated_evidence": records,
            },
        ],
    )
    # citation payload matching needs the record hit in selected evidence:
    host.records = records
    result, events = await _run(host, _run_state())

    assert host.calls["finalizer"] == 2
    assert host.calls["citation_validator"] == 2
    deltas = [e for e in events if e.type == "message.delta"]
    assert len(deltas) == 1
    assert deltas[0].payload["content"] == "Partial [1]"
    assert result.synthesis.validated_final_answer == "Partial [1]"


def _supported_results(count: int) -> list[CitationValidationResult]:
    return [
        CitationValidationResult(
            citation_marker=str(i + 1),
            status=CitationValidationStatus.SUPPORTED,
            reason="validated",
        )
        for i in range(count)
    ]


@pytest.mark.anyio
async def test_best_draft_restored_when_repair_gets_worse():
    host = ScriptedHost(
        final_answers=["First draft [1] [5]", "Worse merged draft [1]"],
    )
    host.validator_results = [
        {
            "unverified_claims": ["missing facet"],
            "citation_validation_results": _supported_results(3),
            "citation_overall_status": CitationValidationStatus.PARTIALLY_SUPPORTED.value,
            "validated_evidence": list(host.records),
        },
        {
            "unverified_claims": ["still bad"],
            "citation_validation_results": _supported_results(1),
            "citation_overall_status": CitationValidationStatus.UNSUPPORTED.value,
            "validated_evidence": list(host.records)[:1],
        },
    ]
    result, events = await _run(host, _run_state())

    assert host.calls["finalizer"] == 2
    assert host.calls["citation_validator"] == 2
    # The better first validated draft is emitted, not the degraded repair.
    assert result.synthesis.validated_final_answer == "First draft [1] [5]"
    delta = next(e for e in events if e.type == "message.delta")
    assert delta.payload["content"] == "First draft [1] [5]"
    assert (
        result.values.get("citation_overall_status")
        == CitationValidationStatus.PARTIALLY_SUPPORTED.value
    )


@pytest.mark.anyio
async def test_single_round_supported_answer_is_unchanged_by_best_draft():
    host = ScriptedHost(final_answers=["Only draft [1] [5]"])
    host.validator_results = [
        {
            "unverified_claims": None,
            "citation_validation_results": _supported_results(2),
            "citation_overall_status": CitationValidationStatus.SUPPORTED.value,
            "validated_evidence": list(host.records),
        }
    ]
    result, events = await _run(host, _run_state())

    assert host.calls["finalizer"] == 1
    assert host.calls["citation_validator"] == 1
    assert result.synthesis.validated_final_answer == "Only draft [1] [5]"
    delta = next(e for e in events if e.type == "message.delta")
    assert delta.payload["content"] == "Only draft [1] [5]"


@pytest.mark.anyio
async def test_orphan_citation_answer_is_suppressed_to_refusal():
    host = ScriptedHost(
        final_answers=["Fabricated [9]"],
        validator_results=[{"unverified_claims": ["9"], "validated_evidence": []}],
    )
    result, events = await _run(host, _run_state(language="vi"))
    assert result.synthesis.validated_final_answer == (
        "Mình chưa thể xác minh câu trả lời từ tài liệu của dự án."
    )
    deltas = [e for e in events if e.type == "message.delta"]
    assert deltas[0].payload["content"] == result.synthesis.validated_final_answer
    assert "Fabricated" not in deltas[0].payload["content"]


@pytest.mark.anyio
async def test_memory_extraction_failure_does_not_fail_the_run():
    host = ScriptedHost(memory_fails=True)
    result, _events = await _run(host, _run_state())
    assert result.synthesis.validated_final_answer == "Final answer [1] [5]"
    assert host.calls["memory_extractor"] == 1


@pytest.mark.anyio
async def test_cancelled_run_publishes_no_delta():
    from app.services.agent.runtime.cancellation import CancellationController

    host = ScriptedHost()

    async def exploding_reasoner(state, config=None):
        await asyncio.sleep(30)

    host.reasoner = exploding_reasoner  # type: ignore[method-assign]
    run_state = _run_state()
    bus = StreamBus(run_id=str(run_state.identity.run_id))
    cancellation = CancellationController(
        run_id=run_state.identity.run_id,
        is_disconnected=lambda: _always_false(),
        total_timeout_s=0,
        user_cancelled_check=lambda run_id: _always_true(),
    )
    runner = AgentLoopRunner(host=host, bus=bus, cancellation=cancellation)
    await cancellation.start()
    try:
        with pytest.raises(Exception):
            await asyncio.wait_for(runner.run(run_state, {"configurable": {}}), timeout=3)
    finally:
        await cancellation.aclose()
    events = [event async for event in bus.subscribe(from_seq=0)]
    assert "message.delta" not in [e.type for e in events]


@pytest.mark.anyio
async def test_repair_path_appends_grounded_scope_repairs(monkeypatch):
    """The sac_answer_repair step runs inside the loop before delta."""
    from types import SimpleNamespace

    from app.shared.enums import CitationValidationStatus

    host = ScriptedHost(final_answers=["Answer [1]"])
    record = host.records[0]

    async def finalizer_with_evidence(state, config=None):
        return {
            "final_answer": "Answer [1]",
            "evidence": [record.model_dump(mode="json")],
        }

    host.finalizer = finalizer_with_evidence  # type: ignore[method-assign]

    fake_service = SimpleNamespace(
        validate_evidence_with_content=lambda records, user_id=None, project_id=None: (
            {record.evidence_id: CitationValidationStatus.SUPPORTED},
            {record.evidence_id: "validated source content"},
        )
    )
    monkeypatch.setattr(
        "app.services.agent.runtime.loop.create_citation_evidence_service",
        lambda: fake_service,
    )
    monkeypatch.setattr(
        "app.services.agent.runtime.loop._missing_answer_facets",
        lambda directive, answer: ["missing-facet"],
    )
    monkeypatch.setattr(
        "app.services.agent.runtime.loop._append_grounded_scope_repairs",
        lambda answer, directive, records, contents: answer + " [repaired]",
    )

    result, events = await _run(host, _run_state())
    assert result.synthesis.validated_final_answer == "Answer [1] [repaired]"
    delta = next(e for e in events if e.type == "message.delta")
    assert delta.payload["content"].endswith("[repaired]")


@pytest.mark.anyio
async def test_empty_final_answer_publishes_no_delta():
    host = ScriptedHost(final_answers=[""])
    result, events = await _run(host, _run_state())
    assert result.synthesis.validated_final_answer == ""
    assert "message.delta" not in [e.type for e in events]


@pytest.mark.anyio
async def test_executor_non_llm_error_propagates():
    host = ScriptedHost()

    async def exploding_executor(state, config=None):
        raise RuntimeError("executor boom")

    host.executor = exploding_executor  # type: ignore[method-assign]
    with pytest.raises(RuntimeError):
        await _run(host, _run_state())


@pytest.mark.anyio
async def test_reasoner_without_code_goes_straight_to_synthesis():
    host = ScriptedHost()

    async def no_code_reasoner(state, config=None):
        host._count("reasoner")
        return {"_pending_code": None}

    host.reasoner = no_code_reasoner  # type: ignore[method-assign]
    result, _events = await _run(host, _run_state())
    assert host.calls.get("executor", 0) == 0
    # No retrieval ever ran, so the draft's markers are orphans and the
    # suppression invariant replaces the answer with the safe refusal.
    assert result.synthesis.validated_final_answer == (
        "I could not verify this answer from the project documents."
    )


@pytest.mark.anyio
async def test_memory_extraction_timeout_does_not_fail_run():
    import time as _time

    host = ScriptedHost()

    async def slow_memory(state, config=None):
        await asyncio.sleep(30)

    host.memory_extractor = slow_memory  # type: ignore[method-assign]
    started = _time.perf_counter()
    result, _events = await _run(host, _run_state(), memory_timeout_s=0.05)
    assert _time.perf_counter() - started < 5.0
    assert result.synthesis.validated_final_answer == "Final answer [1] [5]"


async def _always_false() -> bool:
    return False


async def _always_true() -> bool:
    return True
