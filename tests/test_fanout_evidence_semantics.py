"""Phase 0 contract tests: partial fanout evidence must not be over-rejected."""
from __future__ import annotations

import json
from uuid import uuid4

import pytest

from app.config.settings import settings
from app.services.agent.steps.evidence_io import load_turn_evidence
from app.services.agent.steps.execution_validator import execution_validator_node
from app.shared.enums import StopReason
from app.shared.retrieval_artifacts import (
    begin_retrieval_artifact,
    complete_retrieval_artifact,
    fail_retrieval_artifact,
)


def _write_partial_artifact(directory, run_id: str, hits: list[dict]) -> None:
    path, artifact = begin_retrieval_artifact(directory, run_id, 1)
    complete_retrieval_artifact(
        path,
        artifact,
        hits,
        status="partial",
        variant_status={"alpha": "completed", "beta": "failed"},
        degraded=True,
        total_before_dedup=len(hits),
    )


def test_partial_artifact_is_loaded_as_usable_evidence(tmp_path):
    run_id = str(uuid4())
    _write_partial_artifact(tmp_path, run_id, [{"id": "hit-1", "score": 0.8}])

    loaded = load_turn_evidence(tmp_path, run_id, 1)
    assert loaded.status == "partial"
    assert loaded.degraded is True
    assert loaded.variant_status == {"alpha": "completed", "beta": "failed"}
    assert [hit["id"] for hit in loaded.hits] == ["hit-1"]


def test_failed_artifact_alongside_completed_one_does_not_reject_the_turn(tmp_path):
    run_id = str(uuid4())
    failed_path, failed_artifact = begin_retrieval_artifact(tmp_path, run_id, 1)
    fail_retrieval_artifact(failed_path, failed_artifact, "RuntimeError")

    good_path, good_artifact = begin_retrieval_artifact(tmp_path, run_id, 1)
    complete_retrieval_artifact(good_path, good_artifact, [{"id": "hit-1"}])

    loaded = load_turn_evidence(tmp_path, run_id, 1)
    assert loaded.status == "partial"
    assert loaded.degraded is True
    assert [hit["id"] for hit in loaded.hits] == ["hit-1"]


def _partial_evidence_state(run_id: str, directory) -> dict:
    return {
        "task_id": run_id,
        "current_turn": 1,
        "state_dir": str(directory),
        "turns": [
            {
                "generated_code": "hits = await sdk.fanout('q', ['alpha', 'beta'])",
                "returncode": 0,
            }
        ],
    }


@pytest.mark.anyio
async def test_partial_evidence_is_accepted_when_allowed(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "ALLOW_PARTIAL_EVIDENCE", True)
    run_id = str(uuid4())
    _write_partial_artifact(
        tmp_path,
        run_id,
        [{"id": "hit-1", "score": 0.9, "metadata": {"document_id": "d", "chunk_id": "c"}}],
    )

    result = await execution_validator_node(_partial_evidence_state(run_id, tmp_path))

    assert result["retrieval_artifact_status"] == "partial"
    assert result["selected_evidence"]
    assert result["evidence_count"] == 1
    assert result["stop_reason"] != StopReason.RETRIEVAL_FAILURE


@pytest.mark.anyio
async def test_partial_evidence_is_rejected_when_disallowed(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "ALLOW_PARTIAL_EVIDENCE", False)
    run_id = str(uuid4())
    _write_partial_artifact(
        tmp_path,
        run_id,
        [{"id": "hit-1", "score": 0.9, "metadata": {"document_id": "d", "chunk_id": "c"}}],
    )

    result = await execution_validator_node(_partial_evidence_state(run_id, tmp_path))

    # The turn is routed to artifact recovery; no partial hits are used.
    assert result["retrieval_artifact_status"] == "provider_error"
    assert result["retrieval_artifact_error"] == "partial_evidence_disabled"
    assert result["selected_evidence"] == []
    assert result["artifact_recovery_required"] is True
    assert result["is_complete"] is False


@pytest.mark.anyio
async def test_execution_validator_accepts_partial_evidence_with_compensating_hits(
    tmp_path,
):
    run_id = str(uuid4())
    _write_partial_artifact(
        tmp_path,
        run_id,
        [{"id": "hit-1", "score": 0.9, "metadata": {"document_id": "d", "chunk_id": "c"}}],
    )

    result = await execution_validator_node(
        {
            "task_id": run_id,
            "current_turn": 1,
            "state_dir": str(tmp_path),
            "turns": [
                {
                    "generated_code": "hits = await sdk.fanout('q', ['alpha', 'beta'])",
                    "returncode": 0,
                }
            ],
        }
    )

    assert result["retrieval_artifact_status"] == "partial"
    assert result["selected_evidence"]
    assert result["evidence_count"] == 1
    # A degraded fanout that still produced evidence must not be failed outright.
    assert result["stop_reason"] != StopReason.RETRIEVAL_FAILURE


@pytest.mark.anyio
async def test_execution_validator_does_not_complete_on_degraded_fanout_without_evidence(
    tmp_path,
):
    run_id = str(uuid4())
    path, artifact = begin_retrieval_artifact(tmp_path, run_id, 1)
    complete_retrieval_artifact(
        path,
        artifact,
        [],
        status="failed",
        variant_status={"alpha": "failed", "beta": "failed"},
        degraded=True,
        total_before_dedup=0,
        error_type="fanout_failed",
    )

    state = {
        "task_id": run_id,
        "current_turn": 1,
        "state_dir": str(tmp_path),
        "turns": [
            {
                "generated_code": "hits = await sdk.fanout('q', ['alpha', 'beta'])",
                "returncode": 0,
            }
        ],
    }

    first = await execution_validator_node(state)

    # A fully failed fanout has no evidence at all: the turn must not be
    # reported as a successful completion. It is retried once instead.
    assert first["selected_evidence"] == []
    assert first["is_complete"] is False
    assert first["artifact_recovery_required"] is True
    assert first["retrieval_artifact_status"] == "provider_error"

    second = await execution_validator_node({**state, "artifact_recovery_count": 1})

    # Once recovery is exhausted the turn ends as a retrieval failure.
    assert second["artifact_recovery_required"] is False
    assert second["is_complete"] is True
    assert second["stop_reason"] == StopReason.RETRIEVAL_FAILURE
