"""Phase 0 contract tests: local SDK and runner must share fanout semantics."""
from __future__ import annotations

import asyncio
import json
import logging
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.config.settings import settings
from app.sdk.low_level.retrieval import fanout, fanout_detailed
from app.sdk.types import FanoutOutcome, SearchHit


def _hit(hit_id: str, title: str = "doc") -> SearchHit:
    return SearchHit(
        id=hit_id,
        title=title,
        content=f"content-{hit_id}",
        score=0.9,
        metadata={"document_id": hit_id, "chunk_id": hit_id},
    )


class _VariantStub:
    """Deterministic per-variant retrieval stub."""

    def __init__(self, behaviour: dict[str, object]):
        self.behaviour = behaviour
        self.calls: list[str] = []

    async def __call__(self, query: str, source: str = "index", limit: int = 10, filters=None):
        self.calls.append(query)
        for variant, action in self.behaviour.items():
            if variant in query:
                if isinstance(action, BaseException):
                    raise action
                if action == "timeout":
                    await asyncio.sleep(5)
                return list(action)  # type: ignore[arg-type]
        return []


@pytest.mark.anyio
async def test_fanout_all_variants_succeed_is_not_degraded():
    stub = _VariantStub(
        {
            "alpha": [_hit("a1")],
            "beta": [_hit("b1")],
        }
    )
    with patch("app.sdk.low_level.retrieval.retrieve", new=stub):
        outcome = await fanout_detailed("query", ["alpha {q}", "beta {q}"])

    assert outcome.degraded is False
    assert outcome.status == "completed"
    assert outcome.variant_status == {
        "alpha {q}": "completed",
        "beta {q}": "completed",
    }
    assert [hit.id for hit in outcome.hits] == ["a1", "b1"]
    assert outcome.total_before_dedup == 2


@pytest.mark.anyio
async def test_fanout_one_variant_failure_keeps_sibling_hits_and_marks_degraded():
    stub = _VariantStub(
        {
            "alpha": [_hit("a1")],
            "beta": RuntimeError("provider exploded"),
        }
    )
    with patch("app.sdk.low_level.retrieval.retrieve", new=stub):
        outcome = await fanout_detailed("query", ["alpha {q}", "beta {q}"])

    assert outcome.degraded is True
    assert outcome.status == "partial"
    assert outcome.variant_status == {
        "alpha {q}": "completed",
        "beta {q}": "failed",
    }
    assert [hit.id for hit in outcome.hits] == ["a1"]
    assert outcome.total_before_dedup == 1


@pytest.mark.anyio
async def test_fanout_one_variant_timeout_is_marked_timeout():
    stub = _VariantStub(
        {
            "alpha": [_hit("a1")],
            "slow": "timeout",
        }
    )
    with patch("app.sdk.low_level.retrieval.retrieve", new=stub):
        outcome = await fanout_detailed(
            "query",
            ["alpha {q}", "slow {q}"],
            timeout_s=0.05,
        )

    assert outcome.degraded is True
    assert outcome.status == "partial"
    assert outcome.variant_status["slow {q}"] == "timeout"
    assert [hit.id for hit in outcome.hits] == ["a1"]


@pytest.mark.anyio
async def test_fanout_all_variants_fail_is_failed_without_hits(tmp_path, monkeypatch):
    monkeypatch.setenv("STATE_DIR", str(tmp_path))
    monkeypatch.setenv("TASK_ID", "run-123")
    monkeypatch.setenv("TURN_NUMBER", "1")

    stub = _VariantStub(
        {
            "alpha": RuntimeError("down"),
            "beta": RuntimeError("also down"),
        }
    )
    with patch("app.sdk.low_level.retrieval.retrieve", new=stub):
        outcome = await fanout_detailed("query", ["alpha {q}", "beta {q}"])

    assert outcome.degraded is True
    assert outcome.status == "failed"
    assert outcome.hits == []
    assert outcome.total_before_dedup == 0
    assert set(outcome.variant_status.values()) == {"failed"}

    # The aggregate artifact records the failure so downstream validation can
    # tell a provider failure apart from a malformed artifact.
    artifacts = sorted(tmp_path.glob("retrieval_turn_1_*.json"))
    assert len(artifacts) == 1
    artifact = json.loads(artifacts[0].read_text(encoding="utf-8"))
    assert artifact["status"] == "failed"
    assert artifact["degraded"] is True
    assert artifact["error_type"] == "fanout_failed"
    assert artifact["hits"] == []


@pytest.mark.anyio
async def test_fanout_deduplicates_hits_across_variants():
    stub = _VariantStub(
        {
            "alpha": [_hit("shared"), _hit("a1")],
            "beta": [_hit("shared"), _hit("b1")],
        }
    )
    with patch("app.sdk.low_level.retrieval.retrieve", new=stub):
        outcome = await fanout_detailed("query", ["alpha {q}", "beta {q}"])

    assert outcome.degraded is False
    assert [hit.id for hit in outcome.hits] == ["shared", "a1", "b1"]
    assert outcome.total_before_dedup == 4


@pytest.mark.anyio
async def test_legacy_fanout_returns_plain_hit_list():
    stub = _VariantStub(
        {
            "alpha": [_hit("a1")],
            "beta": RuntimeError("provider exploded"),
        }
    )
    with patch("app.sdk.low_level.retrieval.retrieve", new=stub):
        hits = await fanout("query", ["alpha {q}", "beta {q}"])

    assert isinstance(hits, list)
    assert all(isinstance(hit, SearchHit) for hit in hits)
    assert [hit.id for hit in hits] == ["a1"]


@pytest.mark.anyio
async def test_fanout_writes_single_aggregate_artifact_with_partial_status(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("STATE_DIR", str(tmp_path))
    monkeypatch.setenv("TASK_ID", "run-123")
    monkeypatch.setenv("TURN_NUMBER", "1")

    stub = _VariantStub(
        {
            "alpha": [_hit("a1")],
            "beta": RuntimeError("provider exploded"),
        }
    )
    with patch("app.sdk.low_level.retrieval.retrieve", new=stub):
        outcome = await fanout_detailed("query", ["alpha {q}", "beta {q}"])

    artifacts = sorted(tmp_path.glob("retrieval_turn_1_*.json"))
    assert len(artifacts) == 1, "fanout must write exactly one aggregate artifact"
    artifact = json.loads(artifacts[0].read_text(encoding="utf-8"))
    assert artifact["status"] == "partial"
    assert artifact["degraded"] is True
    assert artifact["variant_status"] == {
        "alpha {q}": "completed",
        "beta {q}": "failed",
    }
    assert artifact["total_before_dedup"] == 1
    assert [hit["id"] for hit in artifact["hits"]] == ["a1"]

    # The aggregate artifact must still load as usable evidence for the turn.
    from app.services.agent.steps.evidence_io import load_turn_evidence

    loaded = load_turn_evidence(tmp_path, "run-123", 1)
    assert loaded.status == "partial"
    assert loaded.degraded is True
    assert [hit["id"] for hit in loaded.hits] == ["a1"]


@pytest.mark.anyio
async def test_runner_fanout_maps_backend_outcome_without_hiding_degradation():
    from app.sdk import runner_client_sdk

    backend_payload = {
        "hits": [_hit("a1").model_dump(mode="json")],
        "variant_status": {"alpha {q}": "completed", "beta {q}": "failed"},
        "degraded": True,
        "total_before_dedup": 1,
        "status": "partial",
    }
    rpc = AsyncMock(return_value=backend_payload)
    with patch.object(runner_client_sdk._RPC, "call", new=rpc):
        outcome = await runner_client_sdk.fanout_detailed(
            "query", ["alpha {q}", "beta {q}"]
        )
        legacy = await runner_client_sdk.fanout("query", ["alpha {q}", "beta {q}"])

    assert isinstance(outcome, FanoutOutcome)
    assert outcome.degraded is True
    assert outcome.status == "partial"
    assert outcome.variant_status == backend_payload["variant_status"]
    assert [hit.id for hit in outcome.hits] == ["a1"]
    assert outcome.total_before_dedup == 1
    assert [hit.id for hit in legacy] == ["a1"]


@pytest.mark.anyio
async def test_local_and_runner_fanout_report_identical_semantics():
    """The same backend outcome must produce identical local/runner results."""
    from app.sdk import runner_client_sdk

    local_stub = _VariantStub(
        {
            "alpha": [_hit("a1")],
            "beta": RuntimeError("provider exploded"),
        }
    )
    with patch("app.sdk.low_level.retrieval.retrieve", new=local_stub):
        local = await fanout_detailed("query", ["alpha {q}", "beta {q}"])

    backend_payload = {
        "hits": [hit.model_dump(mode="json") for hit in local.hits],
        "variant_status": local.variant_status,
        "degraded": local.degraded,
        "total_before_dedup": local.total_before_dedup,
        "status": local.status,
    }
    with patch.object(
        runner_client_sdk._RPC,
        "call",
        new=AsyncMock(return_value=backend_payload),
    ):
        remote = await runner_client_sdk.fanout_detailed("query", ["alpha {q}", "beta {q}"])

    assert remote.status == local.status
    assert remote.degraded == local.degraded
    assert remote.variant_status == local.variant_status
    assert remote.total_before_dedup == local.total_before_dedup
    assert [hit.id for hit in remote.hits] == [hit.id for hit in local.hits]


@pytest.mark.anyio
async def test_fanout_detailed_rejects_empty_variants():
    with pytest.raises(ValueError, match="variants must not be empty"):
        await fanout_detailed("query", [])


@pytest.mark.anyio
async def test_runner_fanout_detailed_rejects_empty_variants():
    from app.sdk import runner_client_sdk

    rpc = AsyncMock()
    with patch.object(runner_client_sdk._RPC, "call", new=rpc):
        with pytest.raises(ValueError, match="variants must not be empty"):
            await runner_client_sdk.fanout_detailed("query", [])

    rpc.assert_not_awaited()


@pytest.mark.anyio
async def test_internal_fanout_endpoint_clamps_requested_concurrency(caplog):
    from app.api.controllers import internal_sdk
    from app.api.controllers.internal_sdk import fanout as fanout_endpoint
    from app.core.internal_sdk_auth import SDKTaskContext

    captured: dict[str, int] = {}

    async def stub_backend(
        base_query: str,
        variants: list[str],
        concurrency: int = 12,
        timeout_s: float | None = None,
    ) -> FanoutOutcome:
        captured["concurrency"] = concurrency
        return FanoutOutcome(hits=[], variant_status={}, degraded=False, total_before_dedup=0)

    context = SDKTaskContext(
        task_id=uuid.UUID("33333333-3333-3333-3333-333333333333"),
        user_id=uuid.UUID("11111111-1111-1111-1111-111111111111"),
        project_id=uuid.UUID("22222222-2222-2222-2222-222222222222"),
        turn_number=1,
    )
    payload = SimpleNamespace(
        base_query="query",
        variants=["alpha {q}", "beta {q}"],
        concurrency=32,
        timeout_s=None,
    )

    with patch(
        "app.api.controllers.internal_sdk.backend_fanout_detailed",
        new=stub_backend,
    ), patch.object(
        internal_sdk.SDK_FANOUT_ENDPOINT_CONCURRENCY_CLAMPED_TOTAL,
        "inc",
    ) as mock_clamp_metric:
        with caplog.at_level(logging.WARNING, logger="app.api.controllers.internal_sdk"):
            response = await fanout_endpoint(payload=payload, context=context)

    assert captured["concurrency"] == settings.SDK_FANOUT_ENDPOINT_MAX_CONCURRENCY
    assert captured["concurrency"] <= 4
    mock_clamp_metric.assert_called_once_with()
    assert "Clamping internal fanout concurrency" in caplog.text
    assert response["status"] == "completed"


@pytest.mark.anyio
async def test_internal_fanout_endpoint_returns_aggregate_outcome():
    from app.api.controllers.internal_sdk import fanout as fanout_endpoint
    from app.core.internal_sdk_auth import SDKTaskContext

    stub = _VariantStub(
        {
            "alpha": [_hit("a1")],
            "beta": RuntimeError("provider exploded"),
        }
    )
    context = SDKTaskContext(
        task_id=uuid.UUID("33333333-3333-3333-3333-333333333333"),
        user_id=uuid.UUID("11111111-1111-1111-1111-111111111111"),
        project_id=uuid.UUID("22222222-2222-2222-2222-222222222222"),
        turn_number=1,
    )
    with patch("app.sdk.low_level.retrieval.retrieve", new=stub):
        payload = await fanout_endpoint(
            payload=type(
                "Payload",
                (),
                {
                    "base_query": "query",
                    "variants": ["alpha {q}", "beta {q}"],
                    "concurrency": 4,
                    "timeout_s": None,
                },
            )(),
            context=context,
        )

    assert payload["status"] == "partial"
    assert payload["degraded"] is True
    assert payload["variant_status"]["beta {q}"] == "failed"
    assert [hit["id"] for hit in payload["hits"]] == ["a1"]
