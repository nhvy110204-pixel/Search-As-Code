import json
from uuid import uuid4

import pytest

from app.services.agent.steps.evidence_io import load_turn_evidence
from app.services.agent.steps.execution_validator import execution_validator_node
from app.sdk.low_level.retrieval import RetrievalProviderError, retrieve
from app.shared.enums import StopReason
from app.shared.retrieval_artifacts import (
    begin_retrieval_artifact,
    complete_retrieval_artifact,
)


def test_artifact_writes_are_atomic_utf8_and_include_empty_results(tmp_path):
    run_id = str(uuid4())
    artifact_path, artifact = begin_retrieval_artifact(tmp_path, run_id, 1)
    complete_retrieval_artifact(
        artifact_path,
        artifact,
        [{"id": "hit", "content": "Tiếng Việt"}],
    )

    raw = artifact_path.read_bytes()
    assert "Tiếng Việt".encode("utf-8") in raw
    assert not list(tmp_path.glob("*.tmp"))
    assert json.loads(raw)["status"] == "completed"

    empty_path, empty_artifact = begin_retrieval_artifact(tmp_path, run_id, 2)
    complete_retrieval_artifact(empty_path, empty_artifact, [])
    loaded = load_turn_evidence(tmp_path, run_id, 2)
    assert loaded.status == "empty"
    assert loaded.hits == []


def test_loader_rejects_malformed_and_wrong_turn_artifacts(tmp_path):
    run_id = str(uuid4())
    path, artifact = begin_retrieval_artifact(tmp_path, run_id, 4)
    complete_retrieval_artifact(path, artifact, [{"id": "hit"}])
    artifact["turn_id"] = 3
    path.write_text(json.dumps(artifact), encoding="utf-8")

    result = load_turn_evidence(tmp_path, run_id, 4)
    assert result.status == "invalid"
    assert result.hits == []
    assert result.error_types == ("scope_mismatch",)

    path.write_text("{", encoding="utf-8")
    result = load_turn_evidence(tmp_path, run_id, 4)
    assert result.status == "invalid"
    assert result.error_types == ("unreadable",)


@pytest.mark.anyio
async def test_sdk_writes_unique_artifact_for_each_retrieval_in_a_turn(
    tmp_path, monkeypatch
):
    run_id = str(uuid4())
    monkeypatch.setenv("STATE_DIR", str(tmp_path))
    monkeypatch.setenv("TASK_ID", run_id)
    monkeypatch.setenv("TURN_NUMBER", "2")
    monkeypatch.delenv("PROJECT_ID", raising=False)
    monkeypatch.setattr(
        "app.sdk.low_level.retrieval.EmbeddingManager.get_provider",
        lambda **_kwargs: type(
            "Provider",
            (),
            {"embed_text": lambda self, _query: [0.1, 0.2]},
        )(),
    )
    monkeypatch.setattr(
        "app.sdk.low_level.retrieval.qdrant_manager.search_vectors",
        lambda **_kwargs: [],
    )

    first = await retrieve("first query")
    second = await retrieve("second query")

    assert first == []
    assert second == []
    artifacts = list(tmp_path.glob("retrieval_turn_2_*.json"))
    assert len(artifacts) == 2
    loaded = load_turn_evidence(tmp_path, run_id, 2)
    assert loaded.status == "empty"
    assert loaded.retrieval_count == 2


@pytest.mark.anyio
async def test_sdk_persists_provider_failure_as_distinct_artifact_state(
    tmp_path, monkeypatch
):
    run_id = str(uuid4())
    monkeypatch.setenv("STATE_DIR", str(tmp_path))
    monkeypatch.setenv("TASK_ID", run_id)
    monkeypatch.setenv("TURN_NUMBER", "1")
    monkeypatch.delenv("PROJECT_ID", raising=False)

    class BrokenProvider:
        def embed_text(self, _query):
            raise RuntimeError("provider unavailable")

    monkeypatch.setattr(
        "app.sdk.low_level.retrieval.EmbeddingManager.get_provider",
        lambda **_kwargs: BrokenProvider(),
    )

    with pytest.raises(RetrievalProviderError):
        await retrieve("query")

    artifacts = list(tmp_path.glob("retrieval_turn_1_*.json"))
    assert len(artifacts) == 1
    artifact = json.loads(artifacts[0].read_text(encoding="utf-8"))
    assert artifact["status"] == "failed"
    assert artifact["error_type"] == "RuntimeError"
    assert load_turn_evidence(tmp_path, run_id, 1).status == "provider_error"


@pytest.mark.anyio
async def test_validator_retries_invalid_artifact_once_then_stops(tmp_path):
    run_id = str(uuid4())
    path, artifact = begin_retrieval_artifact(tmp_path, str(uuid4()), 1)
    complete_retrieval_artifact(path, artifact, [{"id": "foreign"}])
    state = {
        "task_id": run_id,
        "current_turn": 1,
        "state_dir": str(tmp_path),
        "turns": [
            {
                "generated_code": "await sdk.retrieve('query')",
                "returncode": 0,
            }
        ],
    }

    first = await execution_validator_node(state)
    assert first["artifact_recovery_required"] is True
    assert first["artifact_recovery_count"] == 1
    assert first["selected_evidence"] == []

    second = await execution_validator_node(
        {**state, "artifact_recovery_count": 1}
    )
    assert second["artifact_recovery_required"] is False
    assert second["is_complete"] is True
    assert second["stop_reason"] == StopReason.RETRIEVAL_FAILURE


@pytest.mark.anyio
async def test_reasoner_finish_does_not_count_same_failed_turn_as_second_retry():
    result = await execution_validator_node(
        {
            "task_id": str(uuid4()),
            "current_turn": 1,
            "execution_status": "not_executed",
            "artifact_recovery_count": 1,
            "artifact_recovery_required": True,
            "is_complete": True,
            "stop_reason": StopReason.RETRIEVAL_FAILURE,
            "turns": [
                {
                    "generated_code": "await sdk.retrieve('query')",
                    "returncode": 1,
                }
            ],
        }
    )
    assert result["is_complete"] is True
    assert result["stop_reason"] == StopReason.RETRIEVAL_FAILURE
    assert "artifact_recovery_count" not in result


@pytest.mark.anyio
async def test_recovery_attempt_must_perform_retrieval(tmp_path):
    result = await execution_validator_node(
        {
            "task_id": str(uuid4()),
            "current_turn": 2,
            "state_dir": str(tmp_path),
            "artifact_recovery_count": 1,
            "artifact_recovery_attempted": True,
            "turns": [
                {"generated_code": "print('not a retrieval')", "returncode": 0}
            ],
        }
    )
    assert result["retrieval_artifact_error"] == "recovery_omitted_retrieval"
    assert result["artifact_recovery_required"] is False
    assert result["is_complete"] is True
    assert result["stop_reason"] == StopReason.RETRIEVAL_FAILURE


@pytest.mark.anyio
async def test_validator_does_not_retry_a_valid_empty_retrieval(tmp_path):
    run_id = str(uuid4())
    path, artifact = begin_retrieval_artifact(tmp_path, run_id, 1)
    complete_retrieval_artifact(path, artifact, [])
    state = {
        "task_id": run_id,
        "current_turn": 1,
        "state_dir": str(tmp_path),
        "turns": [
            {
                "generated_code": "await sdk.retrieve('query')",
                "returncode": 0,
            }
        ],
        "artifact_recovery_count": 0,
    }

    result = await execution_validator_node(state)
    assert result["retrieval_artifact_status"] == "empty"
    assert result["artifact_recovery_required"] is False
    assert result["artifact_recovery_count"] == 0
    assert result["is_complete"] is True
    assert result["stop_reason"] == StopReason.INSUFFICIENT_EVIDENCE


@pytest.mark.anyio
async def test_validator_requires_reasoning_approval_before_reusing_prior_turn(
    tmp_path,
):
    result = await execution_validator_node(
        {
            "task_id": "run",
            "current_turn": 2,
            "state_dir": str(tmp_path),
            "is_complete": True,
            "selected_evidence": [{"id": "prior"}],
            "selected_evidence_run_id": "run",
            "selected_evidence_turn": 1,
            "evidence_reuse_approved": False,
            "turns": [
                {"generated_code": "print('analyze')", "returncode": 0}
            ],
        }
    )
    assert result["retrieval_artifact_status"] == "missing"
    assert result["is_complete"] is False
    assert result["selected_evidence"] == [{"id": "prior"}]


def test_retrieval_artifact_reader_is_bound_to_the_run_directory(tmp_path):
    run_id = str(uuid4())
    run_directory = tmp_path / run_id
    run_directory.mkdir()
    artifact_path, artifact = begin_retrieval_artifact(
        run_directory,
        run_id,
        1,
    )
    complete_retrieval_artifact(artifact_path, artifact, [{"id": "in-run"}])

    assert load_turn_evidence(run_directory, run_id, 1).hits == [{"id": "in-run"}]
    assert load_turn_evidence(tmp_path, run_id, 1).status == "missing"
