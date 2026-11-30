from __future__ import annotations

import importlib
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest

from app.core.exceptions import ReconciliationError
from app.services.rag.citation_evidence import CitationEvidenceService
from app.shared.enums import CitationValidationStatus
chunk_handler_module = importlib.import_module(
    "app.rag.ingestion.handlers.chunk_handler"
)
dedup_handler_module = importlib.import_module(
    "app.rag.ingestion.handlers.dedup_handler"
)
embed_handler_module = importlib.import_module(
    "app.rag.ingestion.handlers.embed_handler"
)
finalize_handler_module = importlib.import_module(
    "app.rag.ingestion.handlers.finalize_handler"
)
parse_handler_module = importlib.import_module(
    "app.rag.ingestion.handlers.parse_handler"
)
from app.rag.ingestion.pipeline_state import PipelineState
from app.rag.parsing.service import ParseService

FIXTURE = Path(__file__).parent / "fixtures" / "documents" / "phase4_page_aware_sample.pdf"


def _document(document_id, content: bytes) -> SimpleNamespace:
    return SimpleNamespace(
        id=document_id,
        file_name=FIXTURE.name,
        file_content=content,
        is_compressed=False,
        storage_path=None,
        mime_type="application/pdf",
        project_id=None,
        markdown_content=None,
        processing_metadata={},
        blake3_hash="d" * 64,
        chunk_count=0,
        has_partial_failures=False,
        pipeline_state={},
    )


@pytest.mark.anyio
async def test_real_pdf_parse_chunk_dedup_embed_page_metadata(tmp_path: Path) -> None:
    document_id = uuid4()
    project_id = uuid4()
    document = _document(document_id, FIXTURE.read_bytes())
    document.project_id = project_id
    chunks: dict[str, SimpleNamespace] = {}
    uow = SimpleNamespace(
        documents=SimpleNamespace(get=lambda _: document),
        document_chunks=SimpleNamespace(),
        commit=lambda: None,
    )
    state = PipelineState()
    parser_service = ParseService(cache_root=tmp_path / "parse-cache")

    original_service = parse_handler_module.get_parse_service
    parse_handler_module.get_parse_service = lambda: parser_service
    try:
        parse_result = await parse_handler_module.parse_handler(
            uow, document_id, project_id, state
        )
    finally:
        parse_handler_module.get_parse_service = original_service

    assert len(parse_result["source_hash"]) == 64
    assert state.parse.metadata["blocks"]
    assert {block["page_index"] for block in state.parse.metadata["blocks"]} == {0, 1}
    assert [page["page_index"] for page in state.parse.metadata["pages"]] == [0, 1]
    assert all({"start", "end"} <= page.keys() for page in state.parse.metadata["pages"])
    assert all("text" not in page for page in state.parse.metadata["pages"])

    async def embedding_vectors(_provider, texts: list[str]) -> list[list[float]]:
        return [
            [1.0, 0.0, 0.0] if index % 2 == 0 else [0.0, 1.0, 0.0]
            for index, _ in enumerate(texts)
        ]

    with patch.object(
        chunk_handler_module.AsyncOpenAIEmbeddingProvider,
        "embed_texts",
        new=embedding_vectors,
    ):
        chunk_result = await chunk_handler_module.chunk_handler(
            uow, document_id, project_id, state
        )

    chunk_data = chunk_result["chunk_data_list"]
    assert chunk_data
    located = [chunk for chunk in chunk_data if chunk["page_index"] is not None]
    assert len(located) == len(chunk_data)
    assert {chunk["page_index"] for chunk in located} == {0, 1}
    page_texts = {
        page["page_index"]: document.markdown_content[page["start"]:page["end"]]
        for page in state.parse.metadata["pages"]
    }
    for page_index, page_text in page_texts.items():
        page_tokens = re.findall(r"\w+", page_text.casefold())
        chunks_for_page = [
            chunk for chunk in located if chunk["page_index"] == page_index
        ]
        chunk_tokens = [
            token
            for chunk in chunks_for_page
            for token in re.findall(r"\w+", chunk["content"].casefold())
        ]
        assert set(page_tokens) <= set(chunk_tokens)
        assert set(chunk_tokens) <= set(page_tokens)
    assert any(chunk["asset_type"] == "diagram_image" for chunk in located)
    table_chunks = [
        chunk["asset_type"] == "table"
        for chunk in located
    ]
    assert any(table_chunks)
    assert all(chunk["crop"] is not None for chunk in located if chunk["asset_type"] == "table")
    for chunk in located:
        assert chunk["page_number"] == chunk["page_index"] + 1
        assert chunk["source_digest"] == parse_result["source_hash"]
        if chunk["crop"] is not None:
            assert all(0 <= value <= 1 for value in chunk["crop"])
    def insert_chunks(values):
        result = []
        for value in values:
            chunk_id = uuid4()
            chunk = SimpleNamespace(
                id=chunk_id,
                document_id=document_id,
                content=value["content"],
                enriched_content=None,
                chunk_index=value["chunk_index"],
                embedding_id=value["embedding_id"],
                page_index=value["page_index"],
                page_number=value["page_number"],
                crop=value["crop"],
                asset_type=value["asset_type"],
                image_refs=value["image_refs"],
                source_digest=value["source_digest"],
                parser_signature=value["parser_signature"],
                source_schema_version=value["source_schema_version"],
                meta_data=value["meta_data"],
            )
            chunks[str(chunk_id)] = chunk
            result.append((chunk, True))
        return result

    uow.document_chunks.batch_insert_chunks_if_not_exists = insert_chunks
    dedup_result = await dedup_handler_module.dedup_handler(
        uow, document_id, project_id, state
    )
    assert dedup_result["new_chunk_ids"]
    assert all(
        chunks[chunk_id].source_digest == parse_result["source_hash"]
        for chunk_id in dedup_result["new_chunk_ids"]
    )
    assert all(
        chunks[chunk_id].meta_data["page_locator_status"] == "located"
        for chunk_id in dedup_result["new_chunk_ids"]
    )

    user_id = uuid4()
    project = SimpleNamespace(owner_user_id=user_id)

    class CitationUow:
        def __enter__(self):
            self.projects = SimpleNamespace(get_project=lambda _project_id: project)
            self.documents = SimpleNamespace(get=lambda _document_id: document)
            self.document_chunks = SimpleNamespace(
                get=lambda chunk_id: chunks.get(str(chunk_id))
            )
            return self

        def __exit__(self, *_args):
            return None

    citation_chunk = next(
        chunk for chunk in chunks.values() if chunk.page_index is not None
    )
    raw_hit = {
        "id": str(uuid4()),
        "content": citation_chunk.content,
        "score": 1.0,
        "metadata": {
            "document_id": str(document_id),
            "project_id": str(project_id),
            "chunk_id": str(citation_chunk.id),
            "source_digest": citation_chunk.source_digest,
            "page_index": citation_chunk.page_index,
            "page_locator_status": citation_chunk.meta_data["page_locator_status"],
            "crop": citation_chunk.crop,
            "asset_type": citation_chunk.asset_type,
            "image_refs": citation_chunk.image_refs,
            "parser_signature": citation_chunk.parser_signature,
            "source_schema_version": citation_chunk.source_schema_version,
        },
    }
    citation_service = CitationEvidenceService(lambda: CitationUow())
    evidence, issues = citation_service.prepare_evidence(
        [raw_hit],
        project_id=str(project_id),
    )
    assert not issues
    assert len(evidence) == 1
    statuses = citation_service.validate_evidence(
        evidence,
        user_id=str(user_id),
        project_id=str(project_id),
    )
    assert statuses[evidence[0].evidence_id] == CitationValidationStatus.SUPPORTED

    unlocated_hit = {
        **raw_hit,
        "metadata": {**raw_hit["metadata"], "page_index": None},
    }
    rejected_evidence, evidence_issues = citation_service.prepare_evidence(
        [unlocated_hit],
        project_id=str(project_id),
    )
    assert rejected_evidence == []
    assert evidence_issues[0]["status"] == CitationValidationStatus.INVALID_REFERENCE.value

    uow.document_chunks.get = lambda chunk_id: chunks[str(chunk_id)]
    uow.document_chunks.update_embed_status = lambda chunk_id, status: None
    qdrant_payloads: list[dict] = []
    qdrant_embedding_ids: dict[str, object] = {}
    expected_embedding_ids = {
        chunk_id: chunks[chunk_id].embedding_id
        for chunk_id in dedup_result["new_chunk_ids"]
    }
    fake_embedding_service = SimpleNamespace()
    with patch.object(
        embed_handler_module,
        "EmbeddingService",
        return_value=fake_embedding_service,
    ), patch.object(
        embed_handler_module,
        "_embed_batch_with_retry",
        new=AsyncMock(return_value=[[1.0, 0.0, 0.0] for _ in dedup_result["new_chunk_ids"]]),
    ), patch.object(
        embed_handler_module,
        "_upsert_qdrant_with_retry",
        new=AsyncMock(
            side_effect=lambda **kwargs: (
                qdrant_payloads.append(kwargs["payload"]),
                qdrant_embedding_ids.__setitem__(
                    kwargs["payload"]["chunk_id"], kwargs["embedding_id"]
                ),
            )
        ),
    ):
        embed_result = await embed_handler_module.embed_handler(
            uow, document_id, project_id, state
        )

    assert len(embed_result["embedded_chunk_ids"]) == len(dedup_result["new_chunk_ids"])
    assert qdrant_payloads
    assert qdrant_embedding_ids == expected_embedding_ids
    assert all(payload["page_index"] is not None for payload in qdrant_payloads)
    assert all(payload["page_locator_status"] == "located" for payload in qdrant_payloads)
    for payload in qdrant_payloads:
        assert payload["document_id"] == str(document_id)
        assert payload["project_id"] == str(project_id)
        assert payload["chunk_id"]
        assert "file_path" not in payload
        assert "storage_path" not in payload
        assert "file_content" not in payload


@pytest.mark.anyio
async def test_missing_embedded_vector_cannot_finalize_ready() -> None:
    document = SimpleNamespace(
        status=None,
        has_partial_failures=False,
        processing_metadata={},
        chunk_count=0,
    )
    uow = SimpleNamespace(
        documents=SimpleNamespace(get=lambda _: document),
        commit=lambda: None,
    )
    state = PipelineState(
        new_chunk_ids=["chunk-1", "chunk-2"],
        expected_chunk_count=2,
        actual_link_count=2,
        actual_embedded_count=1,
        failed_chunk_ids=[],
    )

    with pytest.raises(ReconciliationError):
        await finalize_handler_module.finalize_handler(
            uow, uuid4(), uuid4(), state
        )
