import asyncio
import json
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.config.settings import settings
from app.core.security import create_access_token, decode_access_token
from app.models.chat_stream_run import ChatStreamRun
from app.schemas.dto.chat import ChatStreamRequest, PreparedChatStream
from app.schemas.dto.source import EvidenceRecord
from app.services.chat.idempotency import ChatStreamIdempotencyHandler
from app.services.chat.providers import ChatStreamChunk
from app.services.agent.runtime.sse_payloads import retrieval_event_payload as _retrieval_event_payload
from app.services.chat.stream import ChatStreamService
from app.services.chat.streamer import (
    ChatStreamer,
    extract_text_content,
    sanitize_user_facing_content,
)
from app.services.user.llm_key_resolver import ResolvedLLMConfig
from app.shared.enums import ChatStreamStatus, CitationValidationStatus


class FakeProvider:
    async def stream_chat(self, messages):
        yield ChatStreamChunk(content="Hello")
        yield ChatStreamChunk(content=" world")
        yield ChatStreamChunk(prompt_tokens=3, completion_tokens=2)


class FailingProvider:
    async def stream_chat(self, messages):
        yield ChatStreamChunk(content="partial")
        raise RuntimeError("provider failed")


class SlowProvider:
    async def stream_chat(self, messages):
        await asyncio.sleep(1)
        yield ChatStreamChunk(content="late")


async def _collect_events(streamer):
    prepared = PreparedChatStream(
        run_id=uuid.uuid4(),
        user_id=uuid.uuid4(),
        session_id=uuid.uuid4(),
        user_message_id=uuid.uuid4(),
        assistant_message_id=uuid.uuid4(),
        messages=[{"role": "user", "content": "Hi"}],
    )

    async def is_disconnected():
        return False

    return [event async for event in streamer.stream_events(
        prepared.messages,
        prepared.assistant_message_id,
        is_disconnected,
        None,
        None,
        None,
        None,
    )]


def _event_data(event):
    return json.loads(event["data"])


def test_stream_events_emit_created_deltas_and_done():
    streamer = ChatStreamer(FakeProvider())
    events = asyncio.run(_collect_events(streamer))

    assert [event["event"] for event in events] == ["message.created", "delta", "delta", "message.done"]
    assert _event_data(events[1])["content"] == "Hello"
    assert _event_data(events[2])["content"] == " world"
    assert _event_data(events[3])["content"] == "Hello world"
    assert _event_data(events[3])["prompt_tokens"] == 3
    assert _event_data(events[3])["completion_tokens"] == 2


def test_stream_events_emit_error_and_mark_failed():
    streamer = ChatStreamer(FailingProvider())
    events = asyncio.run(_collect_events(streamer))

    assert [event["event"] for event in events] == ["message.created", "delta", "error"]
    assert _event_data(events[2])["code"] == "provider_error"


def test_stream_events_emit_timeout_error(monkeypatch):
    monkeypatch.setattr(settings, "CHAT_PROVIDER_CHUNK_TIMEOUT_SECONDS", 0.01)
    streamer = ChatStreamer(SlowProvider())
    events = asyncio.run(_collect_events(streamer))

    assert [event["event"] for event in events] == ["message.created", "error"]
    assert _event_data(events[1])["code"] == "provider_timeout"


def test_sanitize_user_facing_content_removes_tagged_private_reasoning():
    assert sanitize_user_facing_content(
        "Answer <think>private reasoning</think> [1]"
    ) == "Answer  [1]"
    assert sanitize_user_facing_content(
        "Answer <think>unfinished private reasoning"
    ) == "Answer "


def test_extract_text_content_ignores_non_text_model_blocks():
    assert extract_text_content(
        [
            {"type": "reasoning", "text": "private reasoning"},
            {"type": "text", "text": "Visible answer"},
        ]
    ) == "Visible answer"


def test_idempotency_rejects_different_payload():
    user_id = uuid.uuid4()
    session_id = uuid.uuid4()
    handler = ChatStreamIdempotencyHandler(stream_run_repo=None, message_repo=None)
    original_message = "same key original"
    run = ChatStreamRun(
        id=uuid.uuid4(),
        user_id=user_id,
        session_id=session_id,
        client_request_id="req-1",
        status=ChatStreamStatus.COMPLETED,
        model_name=settings.CHAT_MODEL_NAME,
        metadata_={"message_sha256": handler._hash_content(original_message), "parent_id": None},
    )

    with pytest.raises(Exception):
        handler.validate_idempotent_payload(
            run,
            session_id,
            None,
            "different",
        )


def test_decode_access_token_accepts_sub_uuid():
    user_id = uuid.uuid4()
    token = create_access_token(user_id)

    assert decode_access_token(token) == user_id


def test_decode_access_token_rejects_invalid_token():
    with pytest.raises(Exception):
        decode_access_token("not-a-token")


def _evidence(index: int, document_id: uuid.UUID, chunk_id: uuid.UUID) -> EvidenceRecord:
    digest = f"{index:064x}"
    return EvidenceRecord(
        evidence_id=f"cit-{index:024x}",
        evidence_index=index,
        document_id=document_id,
        chunk_id=chunk_id,
        source_digest=digest,
        page_index=2,
        page_number=3,
        crop=(0.1, 0.2, 0.8, 0.9),
        parser_signature="phase8-test-parser",
        preview_url=(
            f"/api/v1/source-preview/documents/{document_id}/pages/2"
            f"?source_digest={digest}"
        ),
    )


def test_retrieval_payload_uses_safe_whitelisted_metadata():
    record = _evidence(1, uuid.uuid4(), uuid.uuid4())
    record.image_refs = [r"C:\private\figure.png", "figure-1"]
    payload = _retrieval_event_payload(
        record,
        title=r"C:\private\report.pdf",
        score=0.75,
        snippet=r"Useful detail sk-abcdefghijklmnop from C:\private\source.pdf and \\server\share\file.txt",
    )

    assert payload["evidence_id"] == record.evidence_id
    assert payload["document_id"] == str(record.document_id)
    assert payload["chunk_id"] == str(record.chunk_id)
    assert payload["page_number"] == 3
    assert payload["crop"] == [0.1, 0.2, 0.8, 0.9]
    assert payload["preview_url"] == record.preview_url
    assert payload["source_digest"] == record.source_digest
    assert payload["title"] == payload["file_name"] == "report.pdf"
    assert payload["snippet"] == "Useful detail [redacted] from [path redacted] and [path redacted]"
    assert payload["score"] == 0.75
    assert payload["image_refs"] == ["figure-1"]
    assert not {
        "storage_path",
        "file_path",
        "file_content",
        "embedding",
        "vector",
        "prompt",
        "cache_path",
    } & payload.keys()


@pytest.mark.anyio
async def test_direct_fallback_streams_only_supported_evidence():
    project_id = uuid.uuid4()
    document_id = uuid.uuid4()
    stale_document_id = uuid.uuid4()
    chunk_id = uuid.uuid4()
    stale_chunk_id = uuid.uuid4()
    supported = _evidence(1, document_id, chunk_id)
    stale = _evidence(2, stale_document_id, stale_chunk_id)

    from app.core.llm.types import LLMError, LLMFailureCode
    from app.services.agent.runtime.loop import AgentLoopRunner

    class FailingHost:
        async def planner(self, state, config=None):
            return {}

        async def reasoner(self, state, config=None):
            raise LLMError(LLMFailureCode.RATE_LIMITED, "provider unavailable")

        async def executor(self, state, config=None):
            return {}

        async def execution_validator(self, state, config=None):
            return {}

        async def observer(self, state, config=None):
            return {}

        async def finalizer(self, state, config=None):
            return {}

        async def citation_validator(self, state, config=None):
            return {}

        async def memory_extractor(self, state, config=None):
            return {}

    def fail_runner(bus, cancellation):
        return AgentLoopRunner(host=FailingHost(), bus=bus, cancellation=cancellation)

    class FakeEvidenceService:
        def prepare_evidence(self, raw_hits, project_id):
            assert len(raw_hits) == 2
            return [supported, stale], []

        def validate_evidence_with_content(self, evidence, user_id, project_id):
            return (
                {
                    supported.evidence_id: CitationValidationStatus.SUPPORTED,
                    stale.evidence_id: CitationValidationStatus.SOURCE_CHANGED,
                },
                {supported.evidence_id: "Authoritative source passage"},
            )

    class FakeGateway:
        def prepare_call(self, **_kwargs):
            return SimpleNamespace()

        async def stream(self, _prepared, messages):
            captured["messages"] = messages
            yield SimpleNamespace(delta_text="Answer [1]", usage=None)

    captured = {}
    first_hit = {
        "embedding_id": "vector-1",
        "score": 0.8,
        "payload": {
            "document_id": str(document_id),
            "project_id": str(project_id),
            "chunk_id": str(chunk_id),
            "source_digest": supported.source_digest,
            "page_index": 2,
            "crop": [0.1, 0.2, 0.8, 0.9],
            "parser_signature": supported.parser_signature,
            "asset_type": "text",
            "content": "Untrusted Qdrant payload content",
            "title": "report.pdf",
        },
    }
    stale_hit = {
        "embedding_id": "vector-2",
        "score": 0.7,
        "payload": {
            "document_id": str(stale_document_id),
            "project_id": str(project_id),
            "chunk_id": str(stale_chunk_id),
            "source_digest": stale.source_digest,
            "page_index": 2,
            "parser_signature": stale.parser_signature,
            "content": "DO NOT SEND STALE SOURCE TO THE MODEL",
            "title": "stale.pdf",
        },
    }
    session_factory = MagicMock(return_value=MagicMock())
    uow = MagicMock()
    uow.chat_sessions.get.return_value = SimpleNamespace(project_id=project_id)
    uow.users.get.return_value = SimpleNamespace(encrypted_custom_api_keys=None)
    uow.documents.get_multi.return_value = []
    service = ChatStreamService(db=MagicMock(), session_factory=session_factory)
    service.outcome = MagicMock()
    prepared = PreparedChatStream(
        run_id=uuid.uuid4(),
        user_id=uuid.uuid4(),
        project_id=project_id,
        session_id=uuid.uuid4(),
        user_message_id=uuid.uuid4(),
        assistant_message_id=uuid.uuid4(),
        messages=[{"role": "user", "content": "Question"}],
    )

    with (
        patch("app.services.chat.direct_rag_fallback.UnitOfWork") as uow_type,
        patch("app.services.chat.stream.UnitOfWork") as stream_uow_type,
        patch("app.services.chat.stream._create_native_runner", side_effect=fail_runner),
        patch("app.services.chat.direct_rag_fallback.EmbeddingManager.get_provider") as get_provider,
        patch(
            "app.services.chat.direct_rag_fallback.qdrant_manager.search_vectors",
            return_value=[first_hit, stale_hit],
        ),
        patch(
            "app.services.chat.direct_rag_fallback.create_citation_evidence_service",
            return_value=FakeEvidenceService(),
        ),
        patch("app.services.chat.direct_rag_fallback.get_llm_gateway", return_value=FakeGateway()),
        patch(
            "app.services.chat.stream.resolve_user_llm_config",
            return_value=ResolvedLLMConfig(),
        ),
        patch("app.services.chat.stream.get_langfuse_callback", return_value=None),
    ):
        uow_type.return_value.__enter__.return_value = uow
        # The stream resolves the project id from the chat session; it must be
        # a real UUID or the stream rejects the session before streaming.
        stream_uow_type.return_value.__enter__.return_value = uow
        get_provider.return_value.embed_text.return_value = [0.1, 0.2]

        events = [
            event
            async for event in service.stream_events(
                prepared,
                is_disconnected=AsyncMock(return_value=False),
            )
        ]

    retrieval_events = [event for event in events if event["event"] == "agent.retrieval"]
    assert len(retrieval_events) == 1
    retrieval_payload = json.loads(retrieval_events[0]["data"])
    assert retrieval_payload["evidence_id"] == supported.evidence_id
    assert retrieval_payload["page_number"] == 3
    assert retrieval_payload["preview_url"] == supported.preview_url
    assert retrieval_payload["source_digest"] == supported.source_digest
    assert retrieval_payload["snippet"] == "Authoritative source passage"

    prompt_content = captured["messages"][1]["content"]
    assert "Authoritative source passage" in prompt_content
    assert "Untrusted Qdrant payload content" not in prompt_content
    assert "DO NOT SEND STALE SOURCE TO THE MODEL" not in prompt_content
    done_payload = _event_data([event for event in events if event["event"] == "message.done"][0])
    assert done_payload["citations"] == [retrieval_payload]
    assert [int(event["id"]) for event in events] == sorted(int(event["id"]) for event in events)
