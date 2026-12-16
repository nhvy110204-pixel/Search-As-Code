"""Mode wire-up: request field -> router -> run state -> cache/idempotency.

Covers the first slice of "Plan mode end-to-end": the per-turn ``mode``
field travels from the HTTP request to the frozen mode snapshot, and the
two places that would otherwise mix turns of different modes (the answer
cache and the idempotency fingerprint) are scoped by it.
"""

from __future__ import annotations

import uuid
from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException

from app.models.chat_stream_run import ChatStreamRun
from app.schemas.dto.chat import ChatStreamRequest
from app.services.agent.modes.contract import AgentMode
from app.services.agent.modes.registry import ModeRegistry
from app.services.agent.modes.router import ModeRouter
from app.services.chat.idempotency import ChatStreamIdempotencyHandler
from app.services.chat.semantic_cache import (
    SemanticCacheManager,
    semantic_query_hash,
)


class _MockRedis:
    """Minimal Redis stand-in (get/set/setex/exists/delete)."""

    def __init__(self) -> None:
        self.store: dict[str, str] = {}

    def get(self, key):
        return self.store.get(key)

    def set(self, key, value, ex=None, nx=False):
        if nx and key in self.store:
            return None
        self.store[key] = value
        return True

    def setex(self, key, ttl, value):
        self.store[key] = value
        return True

    def exists(self, key):
        return 1 if key in self.store else 0

    def delete(self, key):
        return 1 if self.store.pop(key, None) is not None else 0


# -- request field -----------------------------------------------------------


def test_chat_stream_request_accepts_mode_field():
    payload = ChatStreamRequest(
        session_id=uuid.uuid4(),
        message="Xin chào",
        mode="plan",
    )
    assert payload.mode == "plan"


def test_chat_stream_request_mode_is_optional():
    payload = ChatStreamRequest(session_id=uuid.uuid4(), message="Xin chào")
    assert payload.mode is None


def test_chat_stream_request_rejects_overlong_mode():
    with pytest.raises(Exception):
        ChatStreamRequest(
            session_id=uuid.uuid4(),
            message="Xin chào",
            mode="x" * 64,
        )


# -- router ------------------------------------------------------------------


def test_resolve_requested_returns_canonical_id_for_registered_mode():
    router = ModeRouter()
    assert router.resolve_requested("NORMAL") == "normal"
    assert router.resolve_requested(" normal ") == "normal"
    assert router.resolve_requested("normal") == "normal"


def test_resolve_requested_ignores_unknown_mode():
    router = ModeRouter()
    assert router.resolve_requested("does-not-exist") is None
    assert router.resolve_requested("") is None
    assert router.resolve_requested("   ") is None
    assert router.resolve_requested(None) is None


def test_resolve_requested_ignores_disabled_mode():
    registry = ModeRegistry(enabled_modes=["normal"])
    registry.register("plan", lambda: registry.get("normal"))
    router = ModeRouter(registry=registry)
    # "plan" was filtered out by AGENT_MODES_ENABLED -> not registered.
    assert "plan" not in registry
    assert router.resolve_requested("plan") is None


def test_resolve_for_state_prefers_state_mode_over_settings():
    router = ModeRouter()
    snapshot = router.resolve_for_state({"agent_mode": "normal"})
    assert snapshot.mode_id == "normal"
    assert snapshot.source == "state"


# -- cache scope -------------------------------------------------------------


def test_semantic_query_hash_differs_per_mode():
    normal = semantic_query_hash("Python là gì?", "vi", "normal")
    plan = semantic_query_hash("Python là gì?", "vi", "plan")
    assert normal != plan
    assert semantic_query_hash("Python là gì?", "vi") == normal


@pytest.mark.anyio
async def test_semantic_cache_does_not_replay_across_modes():
    mock_redis = _MockRedis()
    with patch(
        "app.services.core.redis_service.redis_cache_service.redis", mock_redis
    ), patch("app.core.qdrant.qdrant_manager.upsert_vector"), patch(
        "app.rag.embeddings.manager.EmbeddingManager.get_provider"
    ) as mock_embed_provider:
        provider = MagicMock()
        provider.embed_text.return_value = [0.1] * 1536
        mock_embed_provider.return_value = provider

        manager = SemanticCacheManager()
        query = "Python tốt ở điểm nào?"
        manager.save_sync(
            query,
            "Python dễ đọc và có hệ sinh thái thư viện rộng.",
            12,
            14,
            query_hash=semantic_query_hash(query, "vi", "normal"),
            language="vi",
            citations=[{"evidence_index": 1}],
            citation_evidence=[{"evidence_id": "cit-123456789012345678901234"}],
            mode="normal",
        )

        cached, _lock = await manager.get_or_lock(query, language="vi", mode="normal")
        assert cached is not None
        assert cached["mode"] == "normal"

        plan_cached, plan_lock = await manager.get_or_lock(
            query, language="vi", mode="plan"
        )
        assert plan_cached is None
        assert plan_lock is True


# -- idempotency fingerprint --------------------------------------------------


def _run_with_metadata(metadata: dict, session_id: uuid.UUID) -> ChatStreamRun:
    return ChatStreamRun(
        id=uuid.uuid4(),
        user_id=uuid.uuid4(),
        session_id=session_id,
        client_request_id="req-1",
        status="streaming",
        metadata_=metadata,
    )


def test_idempotency_rejects_same_key_with_different_mode():
    handler = ChatStreamIdempotencyHandler(
        stream_run_repo=MagicMock(), message_repo=MagicMock()
    )
    session_id = uuid.uuid4()
    run = _run_with_metadata(
        handler.create_run_metadata("Xin chào", None, "normal"), session_id
    )
    handler.validate_idempotent_payload(
        run, session_id, None, "Xin chào", mode="normal"
    )

    with pytest.raises(HTTPException) as excinfo:
        handler.validate_idempotent_payload(
            run, session_id, None, "Xin chào", mode="plan"
        )
    assert excinfo.value.status_code == 409


def test_idempotency_accepts_same_key_with_same_mode():
    handler = ChatStreamIdempotencyHandler(
        stream_run_repo=MagicMock(), message_repo=MagicMock()
    )
    session_id = uuid.uuid4()
    run = _run_with_metadata(
        handler.create_run_metadata("Xin chào", None, "plan"), session_id
    )
    handler.validate_idempotent_payload(
        run, session_id, None, "Xin chào", mode="plan"
    )


def test_idempotency_metadata_records_mode():
    handler = ChatStreamIdempotencyHandler(stream_run_repo=MagicMock(), message_repo=MagicMock())
    assert handler.create_run_metadata("Xin chào", None, "plan")["mode"] == "plan"
    assert handler.create_run_metadata("Xin chào", None, None)["mode"] is None


def test_agent_mode_enum_contains_plan():
    assert AgentMode.PLAN.value == "plan"
