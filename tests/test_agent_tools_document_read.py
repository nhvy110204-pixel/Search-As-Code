"""document.list / document.read tools against a real DB.

Fixtures build a user with two projects; project A holds two documents
(one multi-page with a diagram chunk, one pending), project B holds a
secret document that must never leak into project A's results.
"""
from __future__ import annotations

import hashlib
import uuid

import pytest

from app.core.database import SessionLocal
from app.models.document import Document, DocumentChunk
from app.models.project import Project
from app.models.user import User
from app.services.agent.tools.catalog.document_read import (
    DocumentListArgs,
    DocumentReadArgs,
    document_list_handler,
    document_read_handler,
    register_document_read_tools,
)
from app.services.agent.tools.contract import ToolContext, ToolMode
from app.shared.enums import DocumentStatus


def _hash(seed: str) -> str:
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()


def _ctx(project_id=None, user_id=None):
    return ToolContext(
        user_id=user_id or uuid.uuid4(),
        project_id=project_id,
        run_id=uuid.uuid4(),
        task_id=uuid.uuid4(),
        turn_number=1,
    )


@pytest.fixture
def seeded():
    db = SessionLocal()
    suffix = uuid.uuid4().hex[:8]
    user = User(
        username=f"docread_{suffix}",
        email=f"docread_{suffix}@example.com",
        hashed_password="hashed",
        is_active=True,
    )
    db.add(user)
    db.flush()
    project_a = Project(owner_user_id=user.id, name=f"pa-{suffix}", settings={})
    project_b = Project(owner_user_id=user.id, name=f"pb-{suffix}", settings={})
    db.add_all([project_a, project_b])
    db.flush()

    def make_doc(project, file_name, status, chunk_specs):
        doc = Document(
            user_id=user.id,
            project_id=project.id,
            file_name=file_name,
            file_size_bytes=1024,
            storage_size_bytes=1024,
            mime_type="application/pdf",
            blake3_hash=_hash(f"doc-{file_name}-{suffix}"),
            status=status,
            chunk_count=len(chunk_specs),
        )
        db.add(doc)
        db.flush()
        chunks = []
        for spec in chunk_specs:
            chunk = DocumentChunk(
                document_id=doc.id,
                chunk_index=spec["chunk_index"],
                content=spec["content"],
                chunk_hash=_hash(f"chunk-{file_name}-{spec['chunk_index']}-{suffix}"),
                token_count=10,
                page_number=spec.get("page_number"),
                page_index=spec.get("page_index"),
                crop=spec.get("crop"),
                asset_type=spec.get("asset_type", "text"),
                image_refs=spec.get("image_refs", []),
                source_digest=spec.get("source_digest"),
                parser_signature=spec.get("parser_signature"),
                embedding_id=uuid.uuid4(),
                meta_data={},
            )
            db.add(chunk)
            chunks.append(chunk)
        db.flush()
        return doc, chunks

    doc_a, chunks_a = make_doc(project_a, "alpha.pdf", DocumentStatus.COMPLETED, [
        {"chunk_index": 0, "content": "Page one first chunk.", "page_number": 1, "page_index": 0},
        {"chunk_index": 1, "content": "Page one second chunk.", "page_number": 1, "page_index": 0},
        {
            "chunk_index": 2, "content": "Page two diagram caption.", "page_number": 2, "page_index": 1,
            "asset_type": "diagram_image", "image_refs": ["page-1-visual-0"],
            "source_digest": "a" * 64, "parser_signature": "test-parser",
            "crop": [0.1, 0.1, 0.5, 0.5],
        },
        {"chunk_index": 3, "content": "Page two second chunk.", "page_number": 2, "page_index": 1},
        {"chunk_index": 4, "content": "Page three only chunk.", "page_number": 3, "page_index": 2},
    ])
    doc_a2, chunks_a2 = make_doc(project_a, "beta.pdf", DocumentStatus.PENDING, [
        {"chunk_index": 0, "content": "Beta pending chunk.", "page_number": 1, "page_index": 0},
    ])
    doc_b, chunks_b = make_doc(project_b, "secret.pdf", DocumentStatus.COMPLETED, [
        {"chunk_index": 0, "content": "Foreign secret chunk.", "page_number": 1, "page_index": 0},
    ])
    db.commit()
    for obj in (user, project_a, project_b, doc_a, doc_a2, doc_b, *chunks_a, *chunks_a2, *chunks_b):
        db.refresh(obj)

    data = {
        "user_id": user.id,
        "project_a_id": project_a.id,
        "project_b_id": project_b.id,
        "doc_a_id": doc_a.id,
        "doc_a2_id": doc_a2.id,
        "doc_b_id": doc_b.id,
        "chunks_a": [c.id for c in chunks_a],
        "chunk_b_id": chunks_b[0].id,
    }
    try:
        yield data
    finally:
        doc_ids = [data["doc_a_id"], data["doc_a2_id"], data["doc_b_id"]]
        db.query(DocumentChunk).filter(DocumentChunk.document_id.in_(doc_ids)).delete(
            synchronize_session=False
        )
        db.query(Document).filter(Document.id.in_(doc_ids)).delete(synchronize_session=False)
        db.delete(project_b)
        db.delete(project_a)
        db.delete(user)
        db.commit()
        db.close()


def test_registration_hints_and_contract():
    definitions = []
    register_document_read_tools(definitions.append)
    by_name = {d.name: d for d in definitions}
    assert set(by_name) == {"document.list", "document.read"}

    lst = by_name["document.list"]
    assert lst.args_model is DocumentListArgs
    assert lst.mode is ToolMode.MODEL_CALLABLE
    assert lst.concurrency_safe is True
    assert lst.read_only is True
    assert lst.timeout_s == 10.0
    assert lst.when_to_use == (
        "Use to inventory what documents the project holds before searching, or when the "
        "user asks what files exist / how many documents or pages."
    )
    assert lst.input_format == '{"status": "optional filter", "limit": 50}'
    assert lst.guideline == "Use counts from this inventory, not from search hits, for how-many-documents questions."
    assert lst.phase == "exploration"
    assert DocumentListArgs().limit == 50
    with pytest.raises(Exception):
        DocumentListArgs(limit=201)

    read = by_name["document.read"]
    assert read.args_model is DocumentReadArgs
    assert read.mode is ToolMode.MODEL_CALLABLE
    assert read.concurrency_safe is True
    assert read.timeout_s == 15.0
    assert read.when_to_use == (
        "Use to read a specific article/page/chunk in full after search identified where "
        "it lives, or to inspect a diagram chunk."
    )
    assert read.guideline == "Prefer this over repeated vector searches when the location is known. Quote only what these chunks actually state."
    assert read.note == "Kết quả bị chặn theo trang/chunk đã xin; offset_chunks để đọc tiếp các trang dài."
    assert read.phase == "exploration"
    defaults = DocumentReadArgs()
    assert (defaults.offset_chunks, defaults.limit_chunks) == (0, 5)
    with pytest.raises(Exception):
        DocumentReadArgs(limit_chunks=21)
    with pytest.raises(Exception):
        DocumentReadArgs(page_number=0)


@pytest.mark.anyio
async def test_list_inventory_scoped_to_project(seeded):
    ctx = _ctx(project_id=seeded["project_a_id"], user_id=seeded["user_id"])
    result = await document_list_handler(ctx, DocumentListArgs())

    assert result.success is True
    docs = {d["document_id"]: d for d in result.metadata["documents"]}
    assert set(docs) == {str(seeded["doc_a_id"]), str(seeded["doc_a2_id"])}
    alpha = docs[str(seeded["doc_a_id"])]
    assert alpha["file_name"] == "alpha.pdf"
    assert alpha["status"] == "completed"
    assert alpha["chunk_count"] == 5
    assert alpha["page_count"] == 3
    assert alpha["mime_type"] == "application/pdf"
    assert docs[str(seeded["doc_a2_id"])]["page_count"] == 1
    # Foreign project document must not appear anywhere.
    assert "secret.pdf" not in result.content
    assert str(seeded["doc_b_id"]) not in result.content


@pytest.mark.anyio
async def test_list_status_filter_and_limit(seeded):
    ctx = _ctx(project_id=seeded["project_a_id"], user_id=seeded["user_id"])

    pending = await document_list_handler(ctx, DocumentListArgs(status="pending"))
    assert pending.success is True
    assert [d["file_name"] for d in pending.metadata["documents"]] == ["beta.pdf"]

    limited = await document_list_handler(ctx, DocumentListArgs(limit=1))
    assert limited.success is True
    assert len(limited.metadata["documents"]) == 1
    assert limited.metadata["total"] == 2


@pytest.mark.anyio
async def test_list_requires_project(seeded):
    result = await document_list_handler(_ctx(project_id=None), DocumentListArgs())
    assert result.success is False
    assert "project" in result.content.lower()


@pytest.mark.anyio
async def test_read_by_chunk_id_includes_image_metadata(seeded):
    ctx = _ctx(project_id=seeded["project_a_id"], user_id=seeded["user_id"])
    diagram_chunk_id = seeded["chunks_a"][2]

    result = await document_read_handler(ctx, DocumentReadArgs(chunk_id=str(diagram_chunk_id)))

    assert result.success is True
    assert "Page two diagram caption." in result.content
    assert f"chunk_id={diagram_chunk_id}" in result.content
    assert len(result.sources) == 1
    source = result.sources[0]
    assert source["chunk_id"] == str(diagram_chunk_id)
    assert source["document_id"] == str(seeded["doc_a_id"])
    assert source["page_number"] == 2
    assert source["asset_type"] == "diagram_image"
    assert source["image_refs"] == ["page-1-visual-0"]
    assert result.metadata["sources"] == result.sources

    images = result.metadata["images"]
    assert len(images) == 1
    assert images[0]["chunk_id"] == str(diagram_chunk_id)
    assert images[0]["image_refs"] == ["page-1-visual-0"]
    preview = images[0]["preview_url"]
    assert preview.startswith(f"/api/v1/source-preview/documents/{seeded['doc_a_id']}/pages/1?")
    assert "source_digest=" + "a" * 64 in preview
    assert "crop=0.1%2C0.1%2C0.5%2C0.5" in preview
    # No image bytes/base64 payloads in the text content.
    assert "data:image" not in result.content


@pytest.mark.anyio
async def test_read_by_document_and_page_with_offset_limit(seeded):
    ctx = _ctx(project_id=seeded["project_a_id"], user_id=seeded["user_id"])

    page_two = await document_read_handler(ctx, DocumentReadArgs(
        document_id=str(seeded["doc_a_id"]), page_number=2, limit_chunks=5,
    ))
    assert page_two.success is True
    assert [s["chunk_id"] for s in page_two.sources] == [
        str(seeded["chunks_a"][2]), str(seeded["chunks_a"][3]),
    ]
    assert all(s["page_number"] == 2 for s in page_two.sources)
    assert "Page one first chunk." not in page_two.content

    offset = await document_read_handler(ctx, DocumentReadArgs(
        document_id=str(seeded["doc_a_id"]), page_number=2, offset_chunks=1, limit_chunks=1,
    ))
    assert offset.success is True
    assert [s["chunk_id"] for s in offset.sources] == [str(seeded["chunks_a"][3])]
    assert "Page two second chunk." in offset.content
    assert "Page two diagram caption." not in offset.content


@pytest.mark.anyio
async def test_read_by_document_without_page_applies_offset(seeded):
    ctx = _ctx(project_id=seeded["project_a_id"], user_id=seeded["user_id"])
    result = await document_read_handler(ctx, DocumentReadArgs(
        document_id=str(seeded["doc_a_id"]), offset_chunks=4, limit_chunks=5,
    ))
    assert result.success is True
    assert [s["chunk_id"] for s in result.sources] == [str(seeded["chunks_a"][4])]
    assert "Page three only chunk." in result.content


@pytest.mark.anyio
async def test_read_foreign_chunk_and_document_rejected(seeded):
    ctx = _ctx(project_id=seeded["project_a_id"], user_id=seeded["user_id"])

    foreign_chunk = await document_read_handler(
        ctx, DocumentReadArgs(chunk_id=str(seeded["chunk_b_id"]))
    )
    assert foreign_chunk.success is False
    assert "not in current project" in foreign_chunk.content
    assert "Foreign secret chunk." not in foreign_chunk.content

    foreign_doc = await document_read_handler(
        ctx, DocumentReadArgs(document_id=str(seeded["doc_b_id"]))
    )
    assert foreign_doc.success is False
    assert "not in current project" in foreign_doc.content
    assert "secret.pdf" not in foreign_doc.content


@pytest.mark.anyio
async def test_read_page_without_document_and_missing_project_fail(seeded):
    ctx = _ctx(project_id=seeded["project_a_id"], user_id=seeded["user_id"])

    no_doc = await document_read_handler(ctx, DocumentReadArgs(page_number=2))
    assert no_doc.success is False
    assert "document_id" in no_doc.content

    bare = await document_read_handler(ctx, DocumentReadArgs())
    assert bare.success is False

    no_project = await document_read_handler(
        _ctx(project_id=None, user_id=seeded["user_id"]),
        DocumentReadArgs(chunk_id=str(seeded["chunks_a"][0])),
    )
    assert no_project.success is False
    assert "Page one first chunk." not in no_project.content

    invalid = await document_read_handler(ctx, DocumentReadArgs(chunk_id="not-a-uuid"))
    assert invalid.success is False
