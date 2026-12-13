"""Phase 4 review P0: compute completion policy.

A SaC turn that answers by executing code over input data grounded in the
directive/history completes on its executed stdout — no retrieval
evidence, no forced citations — provided every number in the final answer
appears in that stdout. Invented inputs and invented numbers still fail
through the normal validation/refusal path.
"""
from __future__ import annotations

import json
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.services.agent.runtime.loop import AgentLoopRunner
from app.services.agent.runtime.state import AgentRunState, RunIdentity
from app.services.agent.runtime.stream_bus import StreamBus
from app.services.agent.steps.citation_validator import citation_validator_node
from app.services.agent.steps.execution_validator import execution_validator_node
from app.services.agent.steps.finalizer import finalizer_node
from app.services.agent.steps.observer import observer_node
from app.shared.enums import StopReason

DIRECTIVE = "Dựa vào ví dụ data = [1, 5, 6, 3, 12, 3], hãy tính tổng và trung bình cộng."
COMPUTE_CODE = (
    "data = [1, 5, 6, 3, 12, 3]\n"
    "total = sum(data)\n"
    "print('Tổng:', total)\n"
    "print('Trung bình cộng:', total / len(data))\n"
)
COMPUTE_STDOUT = "Tổng: 30\nTrung bình cộng: 5.0\n"


def _validator_state(tmp_path: Path, *, code=COMPUTE_CODE, stdout=COMPUTE_STDOUT, directive=DIRECTIVE):
    workspace = tmp_path / "ws"
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / "completion_signal.json").write_text(
        json.dumps({"is_complete": True, "coverage_score": 1.0, "confidence_score": 1.0}),
        encoding="utf-8",
    )
    return {
        "task_id": str(uuid.uuid4()),
        "directive": directive,
        "current_turn": 1,
        "turns": [
            {
                "turn_number": 1,
                "generated_code": code,
                "stdout": stdout,
                "stderr": "",
                "returncode": 0,
                "sdk_calls": 0,
                "state_files": [],
                "action_summary": "compute",
                "outcome_summary": "ok",
            }
        ],
        "execution_status": "completed",
        "state_dir": str(workspace),
        "evidence_dir": str(workspace),
        "selected_evidence": [],
        "conversation_history": [],
        "coverage_score": 0.0,
        "confidence_score": 0.0,
        "stagnation_counter": 2,
        "artifact_recovery_attempted": False,
    }


@pytest.mark.anyio
async def test_compute_completion_accepted_for_grounded_inputs(tmp_path):
    result = await execution_validator_node(_validator_state(tmp_path))

    assert result["compute_completed"] is True
    assert result["compute_turn"] == 1
    assert result["compute_stdout"] == COMPUTE_STDOUT
    assert result["is_complete"] is True
    assert result["stop_reason"] == StopReason.COMPLETED
    assert result["coverage_score"] == 1.0
    assert result["stagnation_counter"] == 0


@pytest.mark.anyio
async def test_compute_completion_accepted_without_completion_signal(tmp_path):
    # Benchmark q05 regression: the model's compute code printed the right
    # result but never wrote completion_signal.json. Executed stdout over
    # grounded inputs is proof enough — the self-declared signal is not
    # required (and was never trusted for scores anyway).
    state = _validator_state(tmp_path)
    (Path(state["state_dir"]) / "completion_signal.json").unlink()

    result = await execution_validator_node(state)

    assert result["compute_completed"] is True
    assert result["is_complete"] is True


@pytest.mark.anyio
async def test_compute_completion_rejected_for_invented_inputs(tmp_path):
    state = _validator_state(
        tmp_path,
        code="data = [7, 11, 13]\nprint(sum(data))\n",
        stdout="31\n",
        directive="Hãy tính tổng dãy số bí mật của bạn",
    )
    result = await execution_validator_node(state)

    # The self-declared signal may still complete the search loop, but the
    # turn is NOT compute-verified — synthesis has no grounded proof and
    # refuses instead of answering from invented inputs.
    assert not result.get("compute_completed")


@pytest.mark.anyio
async def test_compute_completion_accepted_for_history_grounded_inputs(tmp_path):
    # Follow-up turn: the literals live in the previous assistant answer,
    # not in the current directive — history is a grounding source too.
    state = _validator_state(
        tmp_path,
        code="data = [1.6, 3.4, 5.5, 9.4]\nprint(len(data), data[2])\n",
        stdout="4 5.5\n",
        directive="Vậy len(data) bằng mấy và data[2] bằng mấy?",
    )
    state["conversation_history"] = [
        {"role": "assistant", "content": "data được khởi tạo là [1.6, 3.4, 5.5, 9.4]"}
    ]
    result = await execution_validator_node(state)

    assert result["compute_completed"] is True


@pytest.mark.anyio
async def test_compute_completion_rejected_for_invented_string_data(tmp_path):
    # Phase 4 review P2: grounding covers string data too — names the model
    # invented (not in directive/history/evidence) must not pass, even when
    # every numeric literal is grounded.
    state = _validator_state(
        tmp_path,
        code=(
            "data = [1, 5, 6, 3, 12, 3]\n"
            "names = ['An', 'Bình', 'Chi']\n"
            "print(names, sum(data))\n"
        ),
        stdout="['An', 'Bình', 'Chi'] 30\n",
    )
    result = await execution_validator_node(state)

    assert not result.get("compute_completed")


@pytest.mark.anyio
async def test_compute_completion_accepted_for_grounded_string_data(tmp_path):
    state = _validator_state(
        tmp_path,
        code=(
            "data = [1, 5, 6, 3, 12, 3]\n"
            "names = ['An', 'Bình', 'Chi']\n"
            "print(names, sum(data))\n"
        ),
        stdout="['An', 'Bình', 'Chi'] 30\n",
        directive=(
            "Với các học sinh An, Bình, Chi và data = [1, 5, 6, 3, 12, 3], "
            "hãy in tên các bạn và tính tổng."
        ),
    )
    result = await execution_validator_node(state)

    assert result["compute_completed"] is True


@pytest.mark.anyio
async def test_compute_completion_rejected_when_stdout_empty(tmp_path):
    state = _validator_state(tmp_path, stdout="")
    result = await execution_validator_node(state)

    assert not result.get("compute_completed")


@pytest.mark.anyio
async def test_compute_completion_rejected_when_code_retrieves(tmp_path):
    state = _validator_state(
        tmp_path,
        code=(
            "from app.sdk import sdk\n"
            "hits = await sdk.retrieve('len() function', limit=5)\n"
            "print(hits)\n"
        ),
    )
    result = await execution_validator_node(state)

    # Retrieval code without a valid artifact takes the existing recovery
    # path — it must never be reclassified as compute completion.
    assert not result.get("compute_completed")


@pytest.mark.anyio
async def test_observer_accepts_compute_completion_despite_stagnation():
    state = {
        "is_complete": False,
        "stop_reason": None,
        "current_turn": 1,
        "max_turns": 10,
        "coverage_score": 0.0,
        "confidence_score": 0.0,
        "stagnation_counter": 3,
        "turns": [{"returncode": 0}],
        "compute_completed": True,
        "compute_turn": 1,
    }
    result = await observer_node(state)

    assert result["is_complete"] is True
    assert result["stop_reason"] == StopReason.COMPLETED


class _FakeGateway:
    def __init__(self, text: str):
        self._text = text

    def prepare_call(self, **_kwargs):
        return SimpleNamespace()

    async def stream(self, _prepared, _messages):
        yield SimpleNamespace(delta_text=self._text)


@pytest.mark.anyio
async def test_finalizer_compute_branch_answers_from_stdout(monkeypatch):
    monkeypatch.setattr(
        "app.services.llm.gateway.get_llm_gateway",
        lambda: _FakeGateway("Tổng là 30 và trung bình cộng là 5.0."),
    )
    state = {
        "directive": DIRECTIVE,
        "project_id": None,
        "current_turn": 1,
        "selected_evidence": [],
        "compute_completed": True,
        "compute_turn": 1,
        "compute_code": COMPUTE_CODE,
        "compute_stdout": COMPUTE_STDOUT,
        "conversation_history": [],
    }
    result = await finalizer_node(state, {"configurable": {}})

    assert "30" in result["final_answer"]
    assert result["evidence"] == []


@pytest.mark.anyio
async def test_citation_validator_accepts_numbers_from_stdout():
    state = {
        "directive": DIRECTIVE,
        "final_answer": "Tổng là 30 và trung bình cộng là 5.0.",
        "current_turn": 1,
        "compute_completed": True,
        "compute_turn": 1,
        "compute_stdout": COMPUTE_STDOUT,
        "evidence": [],
        "citation_retry_counter": 0,
        "stop_reason": None,
    }
    result = await citation_validator_node(state, {"configurable": {}})

    assert result["unverified_claims"] is None
    assert result["citation_overall_status"] == "SUPPORTED"
    assert result["validated_evidence"] == []


@pytest.mark.anyio
async def test_citation_validator_rejects_invented_numbers_then_refuses():
    base = {
        "directive": DIRECTIVE,
        "final_answer": "Tổng là 999.",
        "current_turn": 1,
        "compute_completed": True,
        "compute_turn": 1,
        "compute_stdout": COMPUTE_STDOUT,
        "evidence": [],
        "stop_reason": None,
    }
    first = await citation_validator_node(
        {**base, "citation_retry_counter": 0}, {"configurable": {}}
    )
    assert first["unverified_claims"]
    assert "999" in first["unverified_claims"][0]

    second = await citation_validator_node(
        {**base, "citation_retry_counter": 1}, {"configurable": {}}
    )
    assert second["unverified_claims"] is None
    assert second["stop_reason"] == StopReason.CITATION_VALIDATION_FAILED
    assert "không đề cập" in second["final_answer"]


@pytest.mark.anyio
async def test_citation_validator_compute_bypass_blocked_by_markers():
    # A marker-bearing answer must never take the compute bypass — it goes
    # through normal evidence validation (and fails here: no evidence).
    state = {
        "directive": DIRECTIVE,
        "final_answer": "Tổng là 30 [1].",
        "current_turn": 1,
        "compute_completed": True,
        "compute_turn": 1,
        "compute_stdout": COMPUTE_STDOUT,
        "evidence": [],
        "citation_retry_counter": 0,
        "stop_reason": None,
    }
    result = await citation_validator_node(state, {"configurable": {}})

    assert result["validated_evidence"] == []
    assert result["unverified_claims"], "marker path must not pass via compute bypass"


class _CapturingGateway:
    def __init__(self, text: str):
        self._text = text
        self.messages = None

    def prepare_call(self, **_kwargs):
        return SimpleNamespace()

    async def stream(self, _prepared, messages):
        self.messages = messages
        yield SimpleNamespace(delta_text=self._text)


@pytest.mark.anyio
async def test_finalizer_mixed_evidence_and_compute_artifact(monkeypatch):
    # Retrieved evidence supplies the input data, sandbox computes the
    # result: the writer must see both the evidence entries and the
    # executed artifact.
    from app.schemas.dto.source import EvidenceRecord
    from app.shared.enums import CitationValidationStatus

    record = EvidenceRecord(
        evidence_id="cit-" + "b" * 24,
        evidence_index=1,
        document_id=uuid.uuid4(),
        chunk_id=uuid.uuid4(),
        source_digest="c" * 64,
        page_index=58,
        page_number=59,
        parser_signature="test-parser",
        preview_url=f"/api/v1/source-preview/documents/{uuid.uuid4()}/pages/58",
    )

    class FakeEvidenceService:
        def prepare_evidence(self, hits, project_id=None):
            return [record], []

        def validate_evidence_with_content(self, records, user_id=None, project_id=None):
            return (
                {record.evidence_id: CitationValidationStatus.SUPPORTED},
                {record.evidence_id: "data = [1, 5, 6, 3, 12, 3]"},
            )

    monkeypatch.setattr(
        "app.services.agent.steps.finalizer.create_citation_evidence_service",
        lambda: FakeEvidenceService(),
    )
    capturing_llm = _CapturingGateway("Tổng là 30 [1].")
    monkeypatch.setattr(
        "app.services.llm.gateway.get_llm_gateway",
        lambda: capturing_llm,
    )

    task_id = str(uuid.uuid4())
    state = {
        "task_id": task_id,
        "directive": DIRECTIVE,
        "project_id": None,
        "current_turn": 1,
        "stop_reason": StopReason.COMPLETED,
        "unverified_claims": None,
        "selected_evidence": [
            {
                "title": "Python Programming.pdf",
                "content": "data = [1, 5, 6, 3, 12, 3]",
                "score": 0.9,
                "metadata": {},
            }
        ],
        "selected_evidence_run_id": task_id,
        "selected_evidence_turn": 1,
        "evidence_reuse_approved": False,
        "history_evidence": [],
        "history_reuse_approved": False,
        "conversation_history": [],
        "compute_completed": True,
        "compute_turn": 1,
        "compute_code": COMPUTE_CODE,
        "compute_stdout": COMPUTE_STDOUT,
    }
    result = await finalizer_node(state, {"configurable": {}})

    human_prompt = capturing_llm.messages[-1].content
    assert "[Compute artifact" in human_prompt
    assert "Tổng: 30" in human_prompt
    assert result["final_answer"].startswith("Tổng là 30")


class _ComputeLoopHost:
    """Real validator/observer/finalizer/citation steps; fake search steps."""

    async def planner(self, state, config=None):
        return {}

    async def reasoner(self, state, config=None):
        return {"_pending_code": COMPUTE_CODE}

    async def executor(self, state, config=None):
        workspace = Path(state["state_dir"])
        workspace.mkdir(parents=True, exist_ok=True)
        (workspace / "completion_signal.json").write_text(
            json.dumps(
                {"is_complete": True, "coverage_score": 1.0, "confidence_score": 1.0}
            ),
            encoding="utf-8",
        )
        return {
            "turns": [
                {
                    "turn_number": 1,
                    "generated_code": COMPUTE_CODE,
                    "stdout": COMPUTE_STDOUT,
                    "stderr": "",
                    "returncode": 0,
                    "sdk_calls": 0,
                    "state_files": [],
                    "action_summary": "compute",
                    "outcome_summary": "ok",
                }
            ],
            "current_turn": 1,
            "execution_status": "completed",
            "selected_evidence": [],
            "is_complete": False,
        }

    async def execution_validator(self, state, config=None):
        return await execution_validator_node(state)

    async def observer(self, state, config=None):
        return await observer_node(state)

    async def finalizer(self, state, config=None):
        return await finalizer_node(state, config)

    async def citation_validator(self, state, config=None):
        return await citation_validator_node(state, config)

    async def memory_extractor(self, state, config=None):
        return {}


@pytest.mark.anyio
async def test_native_loop_compute_completion_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "app.services.llm.gateway.get_llm_gateway",
        lambda: _FakeGateway("Tổng là 30 và trung bình cộng là 5.0."),
    )
    run_id = uuid.uuid4()
    identity = RunIdentity(
        run_id=run_id,
        task_id=run_id,
        user_id=uuid.uuid4(),
        project_id=None,
        response_language="vi",
        directive=DIRECTIVE,
    )
    values = {
        "task_id": str(run_id),
        "directive": DIRECTIVE,
        "messages": [],
        "conversation_history": [],
        "history_evidence": [],
        "history_reuse_approved": False,
        "turns": [],
        "turn_summaries": [],
        "current_turn": 0,
        "max_turns": 10,
        "state_dir": str(tmp_path / "ws"),
        "evidence_dir": str(tmp_path / "ws"),
        "state_files": [],
        "selected_evidence": [],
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
        "total_tokens": 0,
        "_pending_code": None,
    }
    run_state = AgentRunState.from_initial_values(identity, values)
    bus = StreamBus(run_id=str(run_id))
    runner = AgentLoopRunner(host=_ComputeLoopHost(), bus=bus)

    await runner.run(run_state, config={"configurable": {}})
    events = [event async for event in bus.subscribe(from_seq=0)]

    final_answer = run_state.synthesis.validated_final_answer or ""
    assert "30" in final_answer
    assert "5.0" in final_answer
    assert run_state.synthesis.citations == []
    deltas = [e for e in events if e.type == "message.delta"]
    assert deltas and "30" in deltas[-1].payload.get("content", "")
