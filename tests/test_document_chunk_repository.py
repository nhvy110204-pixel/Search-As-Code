from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from sqlalchemy.dialects import postgresql

from app.core.unit_of_work import UnitOfWork
from app.repositories.document_chunk import DocumentChunkRepository
from app.schemas.dto.source import SourceRefResponse


def _repository(rows: list[object]) -> tuple[DocumentChunkRepository, MagicMock]:
    db = MagicMock()
    result = MagicMock()
    result.scalars.return_value.all.return_value = rows
    db.execute.return_value = result
    return DocumentChunkRepository(db), db


def _sql(statement: object) -> tuple[str, dict[str, object]]:
    compiled = statement.compile(dialect=postgresql.dialect())
    return str(compiled), compiled.params


def test_get_chunks_by_page_scopes_document_and_uses_zero_based_page_index() -> None:
    document_id = uuid4()
    expected = [object()]
    repository, db = _repository(expected)

    assert repository.get_chunks_by_page(document_id, page_index=0) == expected

    statement = db.execute.call_args.args[0]
    query, params = _sql(statement)
    assert "document_chunks.document_id" in query
    assert "document_chunks.page_index" in query
    assert document_id in params.values()
    assert 0 in params.values()


def test_get_chunks_by_page_accepts_legacy_one_based_page_number() -> None:
    repository, db = _repository([])

    assert repository.get_chunks_by_page(uuid4(), page_number=1) == []

    statement = db.execute.call_args.args[0]
    _, params = _sql(statement)
    assert 0 in params.values()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"page_index": -1},
        {"page_number": 0},
        {},
        {"page_index": 0, "page_number": 1},
    ],
)
def test_get_chunks_by_page_rejects_invalid_page_locator(kwargs: dict[str, int]) -> None:
    repository, _ = _repository([])

    with pytest.raises(ValueError):
        repository.get_chunks_by_page(uuid4(), **kwargs)


def test_get_visual_chunks_filters_asset_type_and_document() -> None:
    document_id = uuid4()
    repository, db = _repository([object()])

    assert repository.get_visual_chunks(document_id, "diagram_image")

    statement = db.execute.call_args.args[0]
    query, params = _sql(statement)
    assert "document_chunks.document_id" in query
    assert "document_chunks.asset_type" in query
    assert document_id in params.values()
    assert "diagram_image" in params.values()


def test_get_visual_chunks_empty_result_is_empty() -> None:
    repository, _ = _repository([])

    assert repository.get_visual_chunks(uuid4(), "table") == []


def test_get_chunks_for_citation_scopes_chunk_ids_to_document() -> None:
    document_id = uuid4()
    repository, db = _repository([object()])
    chunk_id = uuid4()

    assert repository.get_chunks_for_citation(document_id, chunk_ids=[chunk_id])

    statement = db.execute.call_args.args[0]
    query, params = _sql(statement)
    assert "document_chunks.document_id" in query
    assert "document_chunks.id IN" in query
    assert document_id in params.values()
    assert any(chunk_id in value if isinstance(value, list) else chunk_id == value for value in params.values())


def test_get_chunks_for_citation_supports_source_reference_and_rejects_other_document() -> None:
    document_id = uuid4()
    repository, db = _repository([object()])
    reference = SourceRefResponse(
        document_id=document_id,
        source_digest="a" * 64,
        page_index=2,
    )

    assert repository.get_chunks_for_citation(
        document_id,
        source_references=[reference],
    )
    statement = db.execute.call_args.args[0]
    query, params = _sql(statement)
    assert "document_chunks.source_digest" in query
    assert 2 in params.values()

    other_reference = reference.model_copy(update={"document_id": uuid4()})
    with pytest.raises(ValueError):
        repository.get_chunks_for_citation(
            document_id,
            source_references=[other_reference],
        )


def test_batch_dedup_refreshes_same_document_page_metadata() -> None:
    document_id = uuid4()
    embedding_id = uuid4()
    existing = SimpleNamespace(
        document_id=document_id,
        embedding_id=embedding_id,
        chunk_index=0,
        token_count=4,
        page_index=None,
        page_number=None,
        crop=None,
        asset_type="text",
        image_refs=[],
        source_digest="old",
        parser_signature="old",
        source_schema_version=1,
        meta_data={"page_locator_status": "unlocated"},
    )
    repository, db = _repository([])
    repository.find_by_chunk_hash = lambda _chunk_hash, _document_id=None: existing
    refreshed_metadata = {
        "page_locator_status": "located",
        "page_index": 2,
        "page_number": 3,
    }

    result = repository.batch_insert_chunks_if_not_exists(
        [
            {
                "document_id": str(document_id),
                "chunk_index": 7,
                "token_count": 5,
                "chunk_hash": "a" * 64,
                "page_index": 2,
                "page_number": 3,
                "crop": [0.1, 0.1, 0.9, 0.9],
                "asset_type": "table",
                "image_refs": ["table-1"],
                "source_digest": "new-digest",
                "parser_signature": "new-signature",
                "source_schema_version": 1,
                "meta_data": refreshed_metadata,
            }
        ]
    )

    assert result == [(existing, True)]
    assert existing.embedding_id == embedding_id
    assert existing.page_index == 2
    assert existing.page_number == 3
    assert existing.asset_type == "table"
    assert existing.source_digest == "new-digest"
    assert existing.parser_signature == "new-signature"
    assert existing.meta_data == refreshed_metadata
    db.flush.assert_called()


def test_unit_of_work_exposes_document_chunk_repository() -> None:
    uow = UnitOfWork(MagicMock())

    assert isinstance(uow.document_chunks, DocumentChunkRepository)
