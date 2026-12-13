"""Phase 0.5 contract tests: the internal SDK fanout embeds in one batch.

The fanout used to embed every variant on its own (one provider call per
variant). Phase 0.5 embeds all variants with a single batch call, keeps the
variant order, bounds every variant (timeout + result limit) and caps the
deduplicated result with ``top_k``.
"""
from __future__ import annotations

import asyncio
import threading
from typing import Any
from unittest.mock import patch

import pytest

from app.config.settings import settings
from app.rag.embeddings.manager import EmbeddingManager
from app.sdk.low_level.retrieval import fanout_detailed
from app.sdk.types import SearchHit


class _BatchProvider:
    """Embedding provider that records how it was called."""

    def __init__(self) -> None:
        self.batch_calls: list[list[str]] = []
        self.single_calls: list[str] = []

    def embed_text(self, text: str) -> list[float]:
        self.single_calls.append(text)
        return [0.1] * 4

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.batch_calls.append(list(texts))
        return [[0.1] * 4 for _ in texts]


class _TextOnlyProvider:
    """Embedding provider that only supports the single text API."""

    def __init__(self) -> None:
        self.single_calls: list[str] = []

    def embed_text(self, text: str) -> list[float]:
        self.single_calls.append(text)
        return [0.1] * 4


def _install_provider(monkeypatch, provider: Any) -> None:
    monkeypatch.setattr(
        EmbeddingManager,
        "get_provider",
        classmethod(lambda _cls, async_mode: provider),
    )


def _install_retrieval(monkeypatch, hits_per_query: int = 1) -> list[str]:
    """Replace the blocking vector search and the metadata lookup."""
    searched: list[str] = []

    def fake_search(query, query_vector, project_id, filters, limit):
        searched.append(query)
        results = []
        for index in range(hits_per_query):
            results.append(
                {
                    "embedding_id": f"{query}#{index}",
                    "score": 1.0 - (index * 0.1),
                    "payload": {
                        "content": f"content of {query}",
                        "document_id": "doc-1",
                        "chunk_index": index,
                    },
                }
            )
        return results[:limit]

    async def fake_run_db_task(fn, *args, **kwargs):
        return {}

    monkeypatch.setattr(
        "app.sdk.low_level.retrieval._search_index_sync", fake_search
    )
    monkeypatch.setattr(
        "app.sdk.low_level.retrieval.run_db_task", fake_run_db_task
    )
    return searched


@pytest.mark.anyio
async def test_fanout_embeds_every_variant_in_one_batch_call(monkeypatch):
    provider = _BatchProvider()
    _install_provider(monkeypatch, provider)
    _install_retrieval(monkeypatch)

    outcome = await fanout_detailed(
        "base query",
        ["alpha {q}", "beta {q}", "gamma {q}"],
    )

    assert len(provider.batch_calls) == 1, "the variants must be embedded in one batch"
    assert provider.batch_calls[0] == [
        "alpha base query",
        "beta base query",
        "gamma base query",
    ]
    assert provider.single_calls == [], "no variant may be embedded on its own"
    assert outcome.degraded is False
    assert len(outcome.hits) == 3


@pytest.mark.anyio
async def test_fanout_batch_embedding_keeps_the_variant_order(monkeypatch):
    provider = _BatchProvider()
    _install_provider(monkeypatch, provider)
    searched = _install_retrieval(monkeypatch)

    await fanout_detailed("q", ["first {q}", "second {q}", "third {q}"])

    assert provider.batch_calls[0] == ["first q", "second q", "third q"]
    assert searched == ["first q", "second q", "third q"]


@pytest.mark.anyio
async def test_fanout_batch_embedding_falls_back_to_embed_text(monkeypatch):
    """A provider without a batch API still returns one vector per variant."""
    provider = _TextOnlyProvider()
    _install_provider(monkeypatch, provider)
    _install_retrieval(monkeypatch)

    outcome = await fanout_detailed("q", ["alpha {q}", "beta {q}"])

    assert sorted(provider.single_calls) == ["alpha q", "beta q"]
    assert outcome.degraded is False
    assert len(outcome.hits) == 2


@pytest.mark.anyio
async def test_fanout_batch_embedding_recovers_from_a_short_batch(monkeypatch):
    """A provider that drops a vector must not lose that variant."""

    class _ShortBatchProvider(_BatchProvider):
        def embed_texts(self, texts: list[str]) -> list[list[float]]:
            self.batch_calls.append(list(texts))
            # The provider forgot the last vector.
            return [[0.1] * 4 for _ in texts[:-1]]

    provider = _ShortBatchProvider()
    _install_provider(monkeypatch, provider)
    _install_retrieval(monkeypatch)

    outcome = await fanout_detailed("q", ["alpha {q}", "beta {q}"])

    assert sorted(provider.single_calls) == ["alpha q", "beta q"]
    assert outcome.degraded is False
    assert len(outcome.hits) == 2


@pytest.mark.anyio
async def test_fanout_applies_the_per_variant_limit_and_the_final_top_k(
    monkeypatch,
):
    provider = _BatchProvider()
    _install_provider(monkeypatch, provider)
    _install_retrieval(monkeypatch, hits_per_query=5)

    outcome = await fanout_detailed(
        "q",
        ["alpha {q}", "beta {q}"],
        limit_per_variant=2,
        top_k=3,
    )

    # Two hits per variant, deduplicated to four hits, capped to top_k=3.
    assert len(outcome.hits) == 3
    assert outcome.total_before_dedup == 4


@pytest.mark.anyio
async def test_fanout_uses_the_configured_settings_as_defaults(monkeypatch):
    provider = _BatchProvider()
    _install_provider(monkeypatch, provider)
    _install_retrieval(monkeypatch, hits_per_query=5)

    monkeypatch.setattr(settings, "SDK_FANOUT_LIMIT_PER_VARIANT", 1)
    monkeypatch.setattr(settings, "SDK_FANOUT_TOP_K", 2)

    outcome = await fanout_detailed("q", ["alpha {q}", "beta {q}"])

    assert len(outcome.hits) == 2
    assert outcome.total_before_dedup == 2


@pytest.mark.anyio
async def test_fanout_concurrency_is_capped_by_the_request_bound():
    """The requested concurrency is honoured up to the request bound.

    ``SDK_FANOUT_MAX_CONCURRENCY`` is the default, not the hard cap - a caller
    that asks for more must not be throttled below the value it requested.
    """
    from app.sdk.low_level.retrieval import _resolve_fanout_concurrency

    assert _resolve_fanout_concurrency(None) == settings.SDK_FANOUT_MAX_CONCURRENCY
    assert (
        _resolve_fanout_concurrency(settings.SDK_FANOUT_REQUEST_MAX_CONCURRENCY)
        == settings.SDK_FANOUT_REQUEST_MAX_CONCURRENCY
    )
    assert (
        _resolve_fanout_concurrency(settings.SDK_FANOUT_REQUEST_MAX_CONCURRENCY + 10)
        == settings.SDK_FANOUT_REQUEST_MAX_CONCURRENCY
    )
    assert _resolve_fanout_concurrency(0) == 1


def test_fanout_top_k_is_not_below_the_finalizer_evidence_limit():
    """The fanout must not cut the evidence below the finalizer's own cap."""
    from app.services.agent.steps.finalizer import _MAX_FINALIZER_EVIDENCE

    assert settings.SDK_FANOUT_TOP_K >= _MAX_FINALIZER_EVIDENCE, (
        "SDK_FANOUT_TOP_K must not be lower than _MAX_FINALIZER_EVIDENCE"
    )


@pytest.mark.anyio
async def test_fanout_marks_a_slow_variant_as_timeout(monkeypatch):
    provider = _BatchProvider()
    _install_provider(monkeypatch, provider)

    # The vector search runs in a worker thread, so the "slow" variant blocks
    # that thread until the release event is set.
    release = threading.Event()

    def slow_search(query, query_vector, project_id, filters, limit):
        if "slow" in query:
            release.wait(timeout=5)
        return []

    async def fake_run_db_task(fn, *args, **kwargs):
        return {}

    monkeypatch.setattr(
        "app.sdk.low_level.retrieval._search_index_sync", slow_search
    )
    monkeypatch.setattr(
        "app.sdk.low_level.retrieval.run_db_task", fake_run_db_task
    )

    try:
        outcome = await fanout_detailed(
            "q",
            ["fast {q}", "slow {q}"],
            timeout_s=0.05,
        )
    finally:
        release.set()

    assert outcome.degraded is True
    assert outcome.variant_status["slow {q}"] == "timeout"
    assert outcome.variant_status["fast {q}"] == "completed"
