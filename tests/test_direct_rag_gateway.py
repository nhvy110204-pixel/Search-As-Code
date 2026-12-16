"""Direct-RAG fallback must route translation + synthesis via LLMGateway.

A recording fake gateway replaces ``get_llm_gateway`` in the fallback
module; no real LLM is contacted. Assertions pin the forwarding contract
(``reasoning_effort``, legacy keys, stream/idle settings) and that the
synthesis path consumes ``delta_text``/``usage`` from ``LLMStreamChunk``
while ignoring reasoning deltas.
"""
from __future__ import annotations

import asyncio
import json
import time
import uuid
from types import SimpleNamespace

import app.services.chat.direct_rag_fallback as fallback
from app.core.llm.types import LLMResult, LLMStreamChunk
from app.schemas.dto.source import EvidenceRecord
from app.services.chat.direct_rag_fallback import (
    DirectRAGFallbackService,
    _translate_retrieval_query,
)
from app.shared.enums import CitationValidationStatus


class FakeGateway:
    """Records complete_once/prepare_call/stream calls."""

    def __init__(self):
        self.complete_calls: list[dict] = []
        self.prepare_call_kwargs: dict | None = None
        self.stream_args: tuple | None = None
        self.prepared_sentinel = SimpleNamespace(name="prepared-call")

    async def complete_once(self, messages, **kwargs):
        self.complete_calls.append({"messages": messages, **kwargs})
        return LLMResult(content='  "hello retrieval world"  ')

    def prepare_call(self, **kwargs):
        self.prepare_call_kwargs = kwargs
        return self.prepared_sentinel

    async def stream(self, prepared, messages=None, **_kwargs):
        self.stream_args = (prepared, messages)
        yield LLMStreamChunk(
            delta_text="Grounded ",
            delta_reasoning="must not leak into the answer",
            usage={"input_tokens": 11, "output_tokens": 3, "total_tokens": 14},
        )
        yield LLMStreamChunk(
            delta_text="answer [1].",
            usage={"input_tokens": 11, "output_tokens": 7, "total_tokens": 18},
        )
        yield LLMStreamChunk(
            delta_text="",
            finish_reason="stop",
            usage={"input_tokens": 11, "output_tokens": 7, "total_tokens": 18},
        )


def test_translation_goes_through_gateway_complete_once(monkeypatch):
    fake = FakeGateway()
    monkeypatch.setattr(fallback, "get_llm_gateway", lambda: fake)
    with fallback._TRANSLATED_QUERY_LOCK:
        fallback._TRANSLATED_QUERY_CACHE.clear()

    personal_config = {
        "provider": "openai",
        "api_key": "sk-personal",
        "model": "gpt-5",
        "reasoning_effort": "high",
    }
    keys = {"openai": "sk-legacy"}

    async def run():
        first = await _translate_retrieval_query("truy vấn kiểm thử", "proj-1", keys, personal_config)
        second = await _translate_retrieval_query("truy vấn kiểm thử", "proj-1", keys, personal_config)
        return first, second

    first, second = asyncio.run(run())
    assert first == "hello retrieval world"
    assert second == first
    # Cache behaviour unchanged: the repeat call never reaches the gateway.
    assert len(fake.complete_calls) == 1
    call = fake.complete_calls[0]
    assert call["user_llm_config"] is personal_config
    assert call["legacy_api_keys"] is keys
    assert call["reasoning_effort"] == "high"
    assert call["caller"] == "chat.direct_rag"
    assert call["messages"][0]["role"] == "user"
    assert "truy vấn kiểm thử" in call["messages"][0]["content"]


def test_translation_without_personal_config_forwards_none_effort(monkeypatch):
    fake = FakeGateway()
    monkeypatch.setattr(fallback, "get_llm_gateway", lambda: fake)
    with fallback._TRANSLATED_QUERY_LOCK:
        fallback._TRANSLATED_QUERY_CACHE.clear()

    result = asyncio.run(
        _translate_retrieval_query("câu hỏi khác", "proj-2", {"openai": "sk-legacy"}, None)
    )
    assert result == "hello retrieval world"
    assert fake.complete_calls[0]["reasoning_effort"] is None
    assert fake.complete_calls[0]["legacy_api_keys"] == {"openai": "sk-legacy"}


def _synthesis_harness(monkeypatch, personal_llm_config):
    user_id = uuid.uuid4()
    project_id = uuid.uuid4()
    document_id = uuid.uuid4()
    chunk_id = uuid.uuid4()
    evidence = EvidenceRecord(
        evidence_id="cit-" + "a" * 24,
        evidence_index=1,
        document_id=document_id,
        chunk_id=chunk_id,
        source_digest="b" * 64,
        page_index=0,
        page_number=1,
        parser_signature="phase8-test-parser",
        preview_url=f"/api/v1/source-preview/documents/{document_id}/pages/0",
    )
    payload = {
        "title": "source.pdf",
        "content": "Relevant source excerpt.",
        "document_id": str(document_id),
        "project_id": str(project_id),
        "chunk_id": str(chunk_id),
        "source_digest": evidence.source_digest,
        "page_index": 0,
        "page_number": 1,
        "crop": None,
        "parser_signature": evidence.parser_signature,
        "asset_type": "text",
        "image_refs": [],
        "source_schema_version": 1,
    }

    monkeypatch.setattr(
        "app.observability.stage_timing.record_chat_pipeline_stage",
        lambda *_args, **_kwargs: None,
    )

    class EvidenceService:
        def prepare_evidence(self, *_args, **_kwargs):
            return [evidence], []

        def validate_evidence_with_content(self, *_args, **_kwargs):
            return (
                {evidence.evidence_id: CitationValidationStatus.SUPPORTED},
                {evidence.evidence_id: "Relevant source excerpt."},
            )

    class UnitOfWork:
        def __init__(self, *_args, **_kwargs):
            self.documents = SimpleNamespace(
                get_multi=lambda **_filters: [
                    SimpleNamespace(id=document_id, file_name="source.pdf")
                ]
            )

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

    def create_event(event_id, event_name, data):
        return {"id": str(event_id), "event": event_name, "data": json.dumps(data)}

    class Provider:
        def embed_text(self, _query):
            return [0.1]

    completed: dict = {}

    def mark_completed(*args, **_kwargs):
        completed["args"] = args

    monkeypatch.setattr(
        "app.services.chat.direct_rag_fallback.EmbeddingManager.get_provider",
        lambda **_kwargs: Provider(),
    )
    monkeypatch.setattr(
        "app.services.chat.direct_rag_fallback.hybrid_search_vectors",
        lambda **_kwargs: [{
            "embedding_id": str(chunk_id),
            "payload": payload,
            "score": 0.9,
            "retrieval_metadata": {"dense_score": 0.9},
        }],
    )
    monkeypatch.setattr(
        "app.services.chat.direct_rag_fallback.UnitOfWork",
        UnitOfWork,
    )
    monkeypatch.setattr(
        "app.services.chat.direct_rag_fallback.create_citation_evidence_service",
        EvidenceService,
    )

    fake_gateway = FakeGateway()
    monkeypatch.setattr(fallback, "get_llm_gateway", lambda: fake_gateway)

    chat = SimpleNamespace(
        _mark_execution_mode=lambda *_args, **_kwargs: None,
        session_factory=lambda: SimpleNamespace(close=lambda: None),
        streamer=SimpleNamespace(_create_event=create_event),
        outcome=SimpleNamespace(
            mark_completed=mark_completed,
            mark_failed=lambda *_args, **_kwargs: None,
        ),
    )
    prepared = SimpleNamespace(
        run_id=uuid.uuid4(),
        assistant_message_id=uuid.uuid4(),
        user_id=user_id,
        response_language="en",
        conversation_history=[],
    )
    return fake_gateway, completed, chat, prepared, project_id


def test_synthesis_streams_through_gateway_and_forwards_effort(monkeypatch):
    personal_llm_config = {
        "provider": "openai",
        "api_key": "sk-personal",
        "model": "gpt-5",
        "reasoning_effort": "high",
    }
    decrypted_keys = {"openai": "sk-legacy"}
    fake_gateway, completed, chat, prepared, project_id = _synthesis_harness(
        monkeypatch, personal_llm_config
    )
    service = DirectRAGFallbackService(chat)

    async def collect():
        return [
            event
            async for event in service._stream_events(
                prepared=prepared,
                project_id=project_id,
                directive_text="What does the document say?",
                decrypted_keys=decrypted_keys,
                personal_llm_config=personal_llm_config,
                started_at=time.perf_counter(),
                content_parts=[],
                event_id=1,
                fallback_reason="test",
            )
        ]

    events = asyncio.run(collect())

    prepare_kwargs = fake_gateway.prepare_call_kwargs
    assert prepare_kwargs is not None
    assert prepare_kwargs["user_llm_config"] is personal_llm_config
    assert prepare_kwargs["legacy_api_keys"] is decrypted_keys
    assert prepare_kwargs["stream"] is True
    assert prepare_kwargs["reasoning_effort"] == "high"
    # The fallback no longer disables the gateway idle watchdog: it inherits
    # the default per-chunk timer so a stalled provider cannot keep this
    # branch alive until the attempt deadline.
    assert "idle_timeout_s" not in prepare_kwargs
    assert prepare_kwargs["caller"] == "chat.direct_rag"

    assert fake_gateway.stream_args is not None
    streamed_prepared, streamed_messages = fake_gateway.stream_args
    assert streamed_prepared is fake_gateway.prepared_sentinel
    assert [m["role"] for m in streamed_messages] == ["system", "user"]

    deltas = [
        json.loads(event["data"])["content"]
        for event in events
        if event["event"] == "message.delta"
    ]
    # Reasoning deltas are ignored for synthesis; only delta_text lands.
    assert "".join(deltas) == "Grounded answer [1]."
    done = json.loads(
        next(event for event in events if event["event"] == "message.done")["data"]
    )
    assert done["content"] == "Grounded answer [1]."
    # Usage accounting preserved from chunk.usage (max across chunks).
    assert done["prompt_tokens"] == 11
    assert done["completion_tokens"] == 7
    assert done["total_tokens"] == 18
    assert completed["args"][2] == 11
    assert completed["args"][3] == 7
