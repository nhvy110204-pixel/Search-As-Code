"""Shared pytest fixtures.

The suite runs offline: embedding providers are replaced with deterministic
vectors so no test contacts OpenAI, and runtime artifact directories are
redirected into the test's temporary directory so a test run cannot leave
``storage/sac-evidence`` (or sandbox/task artifacts) behind in the repository.
"""
from __future__ import annotations

from typing import List

import pytest

from app.config.settings import settings
from app.rag.embeddings.manager import EmbeddingManager

_EMBEDDING_DIMENSION = 1536
_EMBEDDING_VECTOR = [0.1] * _EMBEDDING_DIMENSION


class _OfflineSyncEmbeddingProvider:
    """Deterministic stand-in for the sync OpenAI embedding provider."""

    def embed_text(self, text: str) -> List[float]:
        if not text or not text.strip():
            raise ValueError("Text cannot be empty")
        return list(_EMBEDDING_VECTOR)

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            raise ValueError("Texts list cannot be empty")
        return [list(_EMBEDDING_VECTOR) for _ in texts]

    @property
    def model_name(self) -> str:
        return "offline-embedding-test"

    @property
    def dimension(self) -> int:
        return _EMBEDDING_DIMENSION


class _OfflineAsyncEmbeddingProvider:
    """Deterministic stand-in for the async OpenAI embedding provider."""

    async def embed_text(self, text: str) -> List[float]:
        if not text or not text.strip():
            raise ValueError("Text cannot be empty")
        return list(_EMBEDDING_VECTOR)

    async def embed_texts(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            raise ValueError("Texts list cannot be empty")
        return [list(_EMBEDDING_VECTOR) for _ in texts]

    @property
    def model_name(self) -> str:
        return "offline-embedding-test"

    @property
    def dimension(self) -> int:
        return _EMBEDDING_DIMENSION


@pytest.fixture
def anyio_backend():
    """anyio plugin runs async tests on asyncio by default via this fixture."""
    return "asyncio"


@pytest.fixture(autouse=True)
def offline_embedding_providers(monkeypatch):
    """Stub EmbeddingManager so graph/service tests never need OpenAI access.

    Tests that patch a provider themselves still override this fixture because
    they install their patch after the fixture has run.
    """
    sync_provider = _OfflineSyncEmbeddingProvider()
    async_provider = _OfflineAsyncEmbeddingProvider()

    def _get_provider(_cls, async_mode: bool = False):
        return async_provider if async_mode else sync_provider

    monkeypatch.setattr(
        EmbeddingManager,
        "get_provider",
        classmethod(_get_provider),
    )
    yield


@pytest.fixture(autouse=True)
def isolated_runtime_storage(tmp_path, monkeypatch):
    """Keep SaC runtime artifacts inside the test temp directory."""
    evidence_root = tmp_path / "sac-evidence"
    sandbox_root = tmp_path / "sandbox-workspaces"
    artifact_root = tmp_path / "task-artifacts"
    evidence_root.mkdir(parents=True, exist_ok=True)
    sandbox_root.mkdir(parents=True, exist_ok=True)
    artifact_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(settings, "EVIDENCE_STORAGE_ROOT", str(evidence_root))
    monkeypatch.setattr(settings, "SANDBOX_WORKSPACE_ROOT", str(sandbox_root))
    monkeypatch.setattr(settings, "ARTIFACT_STORAGE_ROOT", str(artifact_root))
    yield
