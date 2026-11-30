from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.models.document import DocumentChunk
from app.schemas.dto.document_chunk import DocumentChunkCreate
from app.schemas.dto.source import CitationPreviewResponse, SourceRefResponse


def test_document_chunk_page_aware_defaults_and_legacy_locator() -> None:
    assert DocumentChunk.asset_type.default.arg == "text"
    assert DocumentChunk.page_index.property.columns[0].nullable is True
    assert DocumentChunk.crop.property.columns[0].nullable is True

    payload = DocumentChunkCreate(
        document_id=uuid4(),
        chunk_index=0,
        content="legacy",
        chunk_hash="a" * 64,
        embedding_id=uuid4(),
    )
    assert payload.asset_type == "text"
    assert payload.page_index is None
    assert payload.crop is None
    assert payload.image_refs == []


def test_source_ref_rejects_invalid_digest() -> None:
    with pytest.raises(ValidationError):
        SourceRefResponse(document_id=uuid4(), source_digest="not-a-digest")


@pytest.mark.parametrize(
    "crop",
    [(0, 0, 0, 1), (-0.1, 0, 0.5, 1), (0, 0, 1.1, 1), (0, 0.5, 0.5, 0.2)],
)
def test_source_ref_rejects_invalid_crop(crop: tuple[float, float, float, float]) -> None:
    with pytest.raises(ValidationError):
        SourceRefResponse(document_id=uuid4(), source_digest="a" * 64, crop=crop)


def test_source_ref_and_citation_preview_serialize_without_private_paths() -> None:
    document_id = uuid4()
    chunk_id = uuid4()
    source_ref = SourceRefResponse(
        document_id=document_id,
        chunk_id=chunk_id,
        source_digest="b" * 64,
        page_index=2,
        crop=(0.1, 0.2, 0.8, 0.9),
    )
    preview = CitationPreviewResponse(
        citation_id="c1",
        document_id=document_id,
        chunk_id=chunk_id,
        title="Example",
        page_number=3,
        source_ref=source_ref,
        preview_text="Text",
    )

    serialized = preview.model_dump()
    assert serialized["source_ref"]["page_index"] == 2
    assert "file_path" not in serialized
    assert "storage_path" not in serialized
    assert "file_content" not in serialized
