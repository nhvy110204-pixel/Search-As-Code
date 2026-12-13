import asyncio
import json
import time
import uuid
from types import SimpleNamespace

from app.schemas.dto.source import EvidenceRecord
from app.services.chat.direct_rag_fallback import (
    DirectRAGFallbackService,
    _is_abstention_answer,
    _retrieval_limit,
)
from app.shared.enums import CitationValidationStatus


def test_direct_rag_recognizes_vietnamese_and_english_abstentions():
    assert _is_abstention_answer("Tài liệu chưa đủ thông tin về tuple.")
    assert _is_abstention_answer("The PDF does not mention tuples.")
    assert _is_abstention_answer("PDF không khẳng định tuple bất biến.")


def test_direct_rag_does_not_mistake_supported_answer_for_abstention():
    assert not _is_abstention_answer("Toán tử gán trong Python là =.")


def test_simple_rag_uses_one_source_even_when_marked_as_fallback():
    assert _retrieval_limit("simple_rag", is_fallback=True) == 1
    assert _retrieval_limit("simple_rag", is_fallback=False) == 1
    assert _retrieval_limit("direct_rag_fallback", is_fallback=True) == 6


def test_direct_rag_streams_only_the_finalized_answer(monkeypatch):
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
    sequence = []
    timings = {}
    recorded_stages = []

    monkeypatch.setattr(
        "app.observability.stage_timing.record_chat_pipeline_stage",
        lambda stage, _duration: recorded_stages.append(stage),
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

    class FakeGateway:
        def prepare_call(self, **_kwargs):
            return SimpleNamespace()

        async def stream(self, _prepared, _messages):
            yield SimpleNamespace(delta_text="Grounded ", usage=None)
            yield SimpleNamespace(delta_text="answer [1].", usage=None)
            timings["llm_finished_at"] = time.perf_counter()
            sequence.append("llm_finished")

    def create_event(event_id, event_name, data):
        sequence.append(event_name)
        return {
            "id": str(event_id),
            "event": event_name,
            "data": json.dumps(data),
        }

    class Provider:
        def embed_text(self, _query):
            return [0.1]

    def mark_completed(*args, **_kwargs):
        timings["first_delta_at"] = args[5]
        sequence.append("persisted")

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
    monkeypatch.setattr(
        "app.services.chat.direct_rag_fallback.get_llm_gateway",
        lambda: FakeGateway(),
    )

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
    service = DirectRAGFallbackService(chat)

    async def collect():
        started_at = time.perf_counter()
        return [
            event
            async for event in service._stream_events(
                prepared=prepared,
                project_id=project_id,
                directive_text="What does the document say?",
                decrypted_keys={},
                personal_llm_config=None,
                started_at=started_at,
                content_parts=[],
                event_id=1,
                fallback_reason="test",
            )
        ]

    events = asyncio.run(collect())
    deltas = [
        json.loads(event["data"])["content"]
        for event in events
        if event["event"] == "message.delta"
    ]

    assert deltas == ["Grounded ", "answer [1]."]
    assert "".join(deltas) == json.loads(
        next(event for event in events if event["event"] == "message.done")["data"]
    )["content"]
    done_payload = json.loads(
        next(event for event in events if event["event"] == "message.done")["data"]
    )
    assert "simple_rag_retrieval" in done_payload["stage_timings_ms"]
    assert sequence.index("llm_finished") < sequence.index("persisted")
    assert sequence.index("persisted") < sequence.index("message.delta")
    assert timings["first_delta_at"] >= timings["llm_finished_at"]
    assert {
        "simple_rag_query_embedding",
        "simple_rag_retrieval",
        "simple_rag_document_lookup",
        "simple_rag_evidence_validation",
        "simple_rag_llm_ttft",
        "simple_rag_llm_generation",
        "simple_rag_response_persistence",
    }.issubset(recorded_stages)

