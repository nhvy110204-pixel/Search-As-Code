from datetime import datetime, timezone
from types import SimpleNamespace
from uuid import uuid4

from app.services.chat.chat_message import serialize_chat_message
from app.services.agent.runtime.sse_payloads import complete_public_citations
from app.shared.enums import MessageRole, MessageStatus


def test_history_response_restores_validated_citations():
    evidence = {
        "evidence_id": "cit-" + "a" * 24,
        "evidence_index": 3,
        "document_id": str(uuid4()),
        "chunk_id": str(uuid4()),
        "source_digest": "b" * 64,
        "page_index": 5,
        "page_number": 6,
        "parser_signature": "parser-v1",
        "preview_url": "/api/v1/source-preview/documents/example/pages/5",
    }
    now = datetime.now(timezone.utc)
    message = SimpleNamespace(
        id=uuid4(), session_id=uuid4(), parent_id=None,
        role=MessageRole.ASSISTANT, content="Answer [3]",
        status=MessageStatus.COMPLETED, prompt_tokens=1, completion_tokens=2,
        created_at=now, updated_at=now,
        metadata_={"citation_evidence": [evidence, {"evidence_index": 4}]},
    )
    response = serialize_chat_message(message)
    assert len(response.citations) == 1
    assert response.citations[0]["evidence_index"] == 3
    assert response.citations[0]["document_id"] == evidence["document_id"]


def test_complete_public_citations_restores_missing_validated_locators():
    evidence = {
        "evidence_id": "cit-" + "a" * 24,
        "evidence_index": 3,
        "document_id": str(uuid4()),
        "chunk_id": str(uuid4()),
        "source_digest": "b" * 64,
        "page_index": 5,
        "page_number": 6,
        "parser_signature": "parser-v1",
        "preview_url": "/api/v1/source-preview/documents/example/pages/5",
    }
    existing = [{"evidence_index": 1, "title": "Original.pdf"}]
    result = complete_public_citations(existing, [evidence, evidence, {"evidence_index": 9}])
    assert [c["evidence_index"] for c in result] == [1, 3]
    assert result[0]["title"] == "Original.pdf"
    assert result[1]["document_id"] == evidence["document_id"]
