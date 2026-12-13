import importlib
import re
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest

from app.rag.ingestion.handlers.dedup_handler import dedup_handler
from app.rag.ingestion.handlers.chunk_handler import (
    SemanticChunker,
    _page_metadata,
    _validated_page_texts,
    chunk_handler,
)
from app.rag.ingestion.handlers.embed_handler import _qdrant_payload
embed_handler_module = importlib.import_module(
    "app.rag.ingestion.handlers.embed_handler"
)
from app.rag.ingestion.pipeline_state import PipelineState


def test_page_metadata_maps_located_table_block() -> None:
    metadata = _page_metadata(
        "Revenue table: Q1",
        [
            {
                "type": "table",
                "text": "Revenue table: Q1",
                "page_index": 2,
                "crop": [0.1, 0.2, 0.8, 0.9],
            }
        ],
        {
            "source_hash": "source-digest",
            "parser_signature": "parser-signature",
            "source_schema_version": 1,
        },
    )

    assert metadata["page_index"] == 2
    assert metadata["page_number"] == 3
    assert metadata["asset_type"] == "table"
    assert metadata["crop"] == [0.1, 0.2, 0.8, 0.9]
    assert metadata["source_digest"] == "source-digest"
    assert metadata["parser_signature"] == "parser-signature"
    assert metadata["page_locator_status"] == "located"


def test_page_metadata_unions_crops_of_blocks_on_same_page() -> None:
    metadata = _page_metadata(
        "First paragraph. Second paragraph.",
        [
            {
                "type": "text",
                "text": "First paragraph.",
                "page_index": 2,
                "crop": [0.1, 0.2, 0.5, 0.4],
            },
            {
                "type": "text",
                "text": "Second paragraph.",
                "page_index": 2,
                "crop": [0.2, 0.35, 0.9, 0.8],
            },
        ],
        {},
    )

    assert metadata["crop"] == [0.1, 0.2, 0.9, 0.8]


def test_page_metadata_drops_crop_spanning_multiple_pages() -> None:
    metadata = _page_metadata(
        "First paragraph. Second paragraph.",
        [
            {
                "type": "text",
                "text": "First paragraph.",
                "page_index": 2,
                "crop": [0.1, 0.2, 0.5, 0.4],
            },
            {
                "type": "text",
                "text": "Second paragraph.",
                "page_index": 3,
                "crop": [0.2, 0.35, 0.9, 0.8],
            },
        ],
        {},
    )

    assert metadata.get("crop") is None


def test_page_metadata_maps_diagram_refs_without_filesystem_path() -> None:
    metadata = _page_metadata(
        "Architecture diagram",
        [
            {
                "type": "figure",
                "text": "Architecture diagram",
                "page_idx": 0,
                "image_refs": ["figure-1"],
            }
        ],
        {},
    )

    assert metadata["asset_type"] == "diagram_image"
    assert metadata["image_refs"] == ["figure-1"]


def test_page_metadata_leaves_unlocated_chunk_nullable() -> None:
    metadata = _page_metadata(
        "Text without a matching page block",
        [{"text": "Other text", "page_index": 4}],
        {},
    )

    assert metadata.get("page_index") is None
    assert metadata.get("page_number") is None
    assert metadata.get("crop") is None
    assert metadata["page_locator_status"] == "unlocated"


def test_pipeline_state_round_trip_preserves_page_blocks() -> None:
    state = PipelineState()
    state.parse.metadata["blocks"] = [
        {"type": "text", "text": "Page text", "page_index": 4}
    ]
    state.parse.metadata["pages"] = [
        {"page_index": 4, "text": "Page text"}
    ]

    restored = PipelineState.from_dict(state.to_dict())

    assert restored.parse.metadata["blocks"][0]["page_index"] == 4
    assert restored.parse.metadata["pages"][0]["page_index"] == 4


def test_identical_text_on_multiple_pages_remains_unlocated() -> None:
    metadata = _page_metadata(
        "Repeated page text.",
        [
            {"type": "text", "text": "Repeated page text.", "page_index": 0},
            {"type": "text", "text": "Repeated page text.", "page_index": 1},
        ],
        {},
    )

    assert metadata["page_locator_status"] == "unlocated"
    assert metadata.get("page_index") is None


def test_flat_chunk_gets_page_only_from_unique_exact_block_match() -> None:
    exact = _page_metadata(
        "A unique native page block.",
        [{"type": "text", "text": "A unique native page block.", "page_index": 3}],
        {},
    )
    partial = _page_metadata(
        "A larger flattened chunk containing a native page block.",
        [{"type": "text", "text": "native page block", "page_index": 3}],
        {},
    )

    assert exact["page_index"] == 3
    assert exact["page_locator_status"] == "located"
    assert partial.get("page_index") is None
    assert partial["page_locator_status"] == "unlocated"


def test_incomplete_page_map_is_rejected_without_reconstructing_partial_text() -> None:
    markdown = "page one\n\npage two"
    incomplete_pages = [
        {"page_index": 0, "start": 0, "end": 8},
    ]

    assert _validated_page_texts(incomplete_pages, markdown) is None


@pytest.mark.anyio
async def test_page_chunking_keeps_pages_separate_and_preserves_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pages = [
        {
            "page_index": 0,
            "text": (
                "firstpage alpha details. firstpage beta findings. "
                "firstpage gamma summary."
            ),
        },
        {
            "page_index": 1,
            "text": (
                "secondpage delta details. secondpage epsilon findings. "
                "secondpage zeta summary."
            ),
        },
    ]
    chunker = SemanticChunker(
        max_chunk_size=42,
        chunk_overlap=0,
        min_chunk_size=10,
        similarity_percentile=25,
    )

    async def deterministic_embeddings(texts: list[str]) -> list[list[float]]:
        return [[1.0, float(index % 2)] for index, _ in enumerate(texts)]

    monkeypatch.setattr(chunker.embedding_provider, "embed_texts", deterministic_embeddings)
    chunks = await chunker.chunk_pages(pages)

    assert chunks
    assert {chunk["page_index"] for chunk in chunks} == {0, 1}

    token_counts = {}
    for page in pages:
        token_counts[page["page_index"]] = sorted(
            re.findall(r"\w+", page["text"].casefold())
        )
    chunk_token_counts = {
        page_index: sorted(
            token
            for chunk in chunks
            if chunk["page_index"] == page_index
            for token in re.findall(r"\w+", chunk["content"].casefold())
        )
        for page_index in (0, 1)
    }
    assert chunk_token_counts == token_counts
    assert all(
        ("firstpage" in chunk["content"]) != ("secondpage" in chunk["content"])
        for chunk in chunks
    )


def test_qdrant_payload_contains_page_metadata_without_private_fields() -> None:
    chunk = SimpleNamespace(
        page_index=1,
        page_number=2,
        crop=[0.0, 0.0, 1.0, 1.0],
        asset_type="diagram_image",
        image_refs=["diagram-1"],
        source_digest="a" * 64,
        parser_signature="b" * 64,
        source_schema_version=1,
        meta_data={"page_locator_status": "located"},
    )

    payload = _qdrant_payload(
        uuid4(),
        uuid4(),
        uuid4(),
        3,
        "diagram content",
        "c" * 64,
        chunk,
    )

    assert payload["page_index"] == 1
    assert payload["page_number"] == 2
    assert payload["page_locator_status"] == "located"
    assert payload["asset_type"] == "diagram_image"
    assert payload["image_refs"] == ["diagram-1"]
    assert "file_path" not in payload
    assert "storage_path" not in payload
    assert "file_content" not in payload


@pytest.mark.anyio
async def test_dedup_passes_page_metadata_and_does_not_create_new_embedding_for_duplicate() -> None:
    document_id = uuid4()
    existing_chunk = SimpleNamespace(id=uuid4())
    chunk_data = {
        "document_id": str(document_id),
        "chunk_index": 0,
        "content": "duplicate",
        "chunk_hash": "d" * 64,
        "page_index": 4,
        "page_number": 5,
        "asset_type": "table",
        "source_digest": "e" * 64,
    }
    uow = SimpleNamespace(
        documents=SimpleNamespace(get=lambda _: SimpleNamespace()),
        document_chunks=SimpleNamespace(
            batch_insert_chunks_if_not_exists=lambda values: [
                (existing_chunk, False)
            ],
        ),
    )
    pipeline_state = SimpleNamespace(
        chunk=SimpleNamespace(metadata={"chunk_data_list": [chunk_data]}),
        new_chunk_ids=[],
        existing_chunk_ids=[],
    )

    result = await dedup_handler(uow, document_id, uuid4(), pipeline_state)

    assert result["new_chunk_ids"] == []
    assert result["existing_chunk_ids"] == [str(existing_chunk.id)]
    assert pipeline_state.chunk.metadata["chunk_data_list"][0]["page_index"] == 4


@pytest.mark.anyio
async def test_chunk_handler_preserves_native_page_metadata_without_name_error() -> None:
    document_id = uuid4()
    document = SimpleNamespace(
        markdown_content="Native page text.",
        processing_metadata={
            "parser": {
                "source_hash": "a" * 64,
                "parser_signature": "b" * 64,
            }
        },
        blake3_hash="c" * 64,
    )
    uow = SimpleNamespace(
        documents=SimpleNamespace(get=lambda _: document),
    )
    state = PipelineState()
    state.parse.metadata["blocks"] = [
        {"type": "text", "text": "Native page text.", "page_index": 1}
    ]
    fake_chunker = SimpleNamespace(
        chunk=AsyncMock(return_value=[{"content": "Native page text.", "header": ""}])
    )

    with patch(
        "app.rag.ingestion.handlers.chunk_handler.SemanticChunker",
        return_value=fake_chunker,
    ):
        result = await chunk_handler(uow, document_id, uuid4(), state)

    chunk = result["chunk_data_list"][0]
    assert chunk["page_index"] == 1
    assert chunk["page_number"] == 2
    assert chunk["source_digest"] == "a" * 64


@pytest.mark.anyio
async def test_chunk_handler_keeps_all_text_unlocated_when_page_map_is_incomplete() -> None:
    document_id = uuid4()
    markdown = "First page text.\n\nSecond page text."
    document = SimpleNamespace(
        markdown_content=markdown,
        processing_metadata={
            "parser": {
                "source_hash": "a" * 64,
                "parser_signature": "b" * 64,
            }
        },
        blake3_hash="c" * 64,
    )
    uow = SimpleNamespace(documents=SimpleNamespace(get=lambda _: document))
    state = PipelineState()
    state.parse.metadata["pages"] = [
        {"page_index": 0, "start": 0, "end": len("First page text.")}
    ]
    state.parse.metadata["blocks"] = [
        {"type": "text", "text": "First page text.", "page_index": 0}
    ]
    fake_chunker = SimpleNamespace(
        chunk=AsyncMock(
            return_value=[{"content": markdown, "header": ""}]
        ),
        chunk_pages=AsyncMock(side_effect=AssertionError("partial map must not be used")),
    )

    with patch(
        "app.rag.ingestion.handlers.chunk_handler.SemanticChunker",
        return_value=fake_chunker,
    ):
        result = await chunk_handler(uow, document_id, uuid4(), state)

    chunk = result["chunk_data_list"][0]
    assert chunk["content"] == markdown
    assert chunk["page_index"] is None
    assert chunk["page_number"] is None
    assert chunk["meta_data"]["page_locator_status"] == "unlocated"


@pytest.mark.anyio
async def test_identical_chunk_text_on_multiple_pages_is_not_assigned_one_page() -> None:
    document_id = uuid4()
    markdown = "Repeated visual caption.\n\nRepeated visual caption."
    document = SimpleNamespace(
        markdown_content=markdown,
        processing_metadata={"parser": {"source_hash": "a" * 64}},
        blake3_hash="b" * 64,
    )
    uow = SimpleNamespace(documents=SimpleNamespace(get=lambda _: document))
    state = PipelineState()
    state.parse.metadata["pages"] = [
        {"page_index": 0, "start": 0, "end": 24},
        {"page_index": 1, "start": 26, "end": len(markdown)},
    ]
    state.parse.metadata["blocks"] = [
        {"type": "figure", "text": "Repeated visual caption.", "page_index": 0},
        {"type": "figure", "text": "Repeated visual caption.", "page_index": 1},
    ]
    fake_chunker = SimpleNamespace(
        chunk_pages=AsyncMock(
            return_value=[
                {"content": "Repeated visual caption.", "page_index": 0},
                {"content": "Repeated visual caption.", "page_index": 1},
            ]
        ),
        chunk=AsyncMock(side_effect=AssertionError("valid page map should be used")),
    )

    with patch(
        "app.rag.ingestion.handlers.chunk_handler.SemanticChunker",
        return_value=fake_chunker,
    ):
        result = await chunk_handler(uow, document_id, uuid4(), state)

    assert len(result["chunk_data_list"]) == 2
    assert all(chunk["page_index"] is None for chunk in result["chunk_data_list"])
    assert all(
        chunk["meta_data"]["page_locator_status"] == "unlocated"
        for chunk in result["chunk_data_list"]
    )


@pytest.mark.anyio
async def test_qdrant_failure_returns_failed_chunk_for_pipeline_reconciliation() -> None:
    document_id = uuid4()
    chunk_id = uuid4()
    chunk = SimpleNamespace(
        id=chunk_id,
        content="Source-only chunk text.",
        enriched_content="Unverified summary that must not enter Qdrant.",
        chunk_index=0,
        embedding_id=None,
        page_index=None,
        page_number=None,
        crop=None,
        asset_type="text",
        image_refs=[],
        source_digest="a" * 64,
        parser_signature="b" * 64,
        source_schema_version=1,
    )
    uow = SimpleNamespace(
        documents=SimpleNamespace(get=lambda _: SimpleNamespace()),
        document_chunks=SimpleNamespace(
            get=lambda _: chunk,
            update_embed_status=lambda *_: None,
        ),
        commit=lambda: None,
    )
    state = SimpleNamespace(
        new_chunk_ids=[str(chunk_id)],
        existing_chunk_ids=[],
        embedded_chunk_ids=[],
        failed_chunk_ids=[],
        actual_embedded_count=0,
    )
    embedding_service = SimpleNamespace(
        embed_texts_async=AsyncMock(return_value=[[0.1, 0.2]]),
        embed_text_async=AsyncMock(return_value=[0.1, 0.2]),
    )

    embed_batch = AsyncMock(return_value=[[0.1, 0.2]])
    with patch.object(
        embed_handler_module,
        "EmbeddingService",
        return_value=embedding_service,
    ), patch.object(
        embed_handler_module,
        "_embed_batch_with_retry",
        new=embed_batch,
    ), patch.object(
        embed_handler_module,
        "_upsert_qdrant_with_retry",
        side_effect=RuntimeError("qdrant unavailable"),
    ):
        result = await embed_handler_module.embed_handler(
            uow, document_id, uuid4(), state
        )

    assert result["embedded_chunk_ids"] == []
    assert result["failed_chunk_ids"] == [str(chunk_id)]
    assert embed_batch.await_args.args[1] == ["Source-only chunk text."]
