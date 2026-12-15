"""Direct document inventory/read tools (project-scoped, no vector search).

``document.list`` inventories the current project's documents and
``document.read`` reads chunks directly by chunk/document/page. Project
scope always comes from ``ToolContext``; document/chunk existence outside
the current project is never revealed.
"""

from __future__ import annotations

import logging
import uuid
from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models.document import DocumentChunk
from app.repositories.document import DocumentRepository
from app.repositories.document_chunk import DocumentChunkRepository
from app.services.agent.runtime.db import run_db_task
from app.services.agent.tools.contract import ToolContext, ToolDefinition, ToolMode, ToolResult

logger = logging.getLogger(__name__)

#: Cap image refs echoed into metadata so a chunk carrying many refs (or a
#: stray data URI) cannot bloat the tool result. Refs are ids/paths only;
#: image bytes are never embedded.
_MAX_IMAGE_REFS = 10
_MAX_REF_CHARS = 500


class DocumentListArgs(BaseModel):
    status: str | None = Field(default=None, description="Optional document status filter (e.g. 'completed', 'pending', 'failed').")
    limit: int = Field(default=50, ge=1, le=200, description="Maximum documents to return (1-200).")


class DocumentReadArgs(BaseModel):
    document_id: str | None = Field(default=None, description="Document to read; required together with page_number.")
    chunk_id: str | None = Field(default=None, description="Single chunk to read directly; takes precedence over document_id/page_number.")
    page_number: int | None = Field(default=None, ge=1, description="One-based page to read within document_id.")
    offset_chunks: int = Field(default=0, ge=0, description="Chunks to skip from the start (within the page when page_number is given).")
    limit_chunks: int = Field(default=5, ge=1, le=20, description="Maximum chunks to return (1-20).")


def _parse_uuid(value: str | None) -> uuid.UUID | None:
    if value is None:
        return None
    try:
        return uuid.UUID(str(value))
    except (TypeError, ValueError):
        return None


def _status_value(status: Any) -> str:
    return str(getattr(status, "value", status))


def _page_number(chunk: Any) -> int | None:
    if getattr(chunk, "page_number", None) is not None:
        return int(chunk.page_number)
    if getattr(chunk, "page_index", None) is not None:
        return int(chunk.page_index) + 1
    return None


def _bounded_refs(refs: Any) -> list[str]:
    out: list[str] = []
    for ref in list(refs or [])[:_MAX_IMAGE_REFS]:
        text = str(ref)
        if text.startswith("data:"):
            continue
        out.append(text[:_MAX_REF_CHARS])
    return out


def _chunk_to_plain(chunk: Any) -> dict[str, Any]:
    return {
        "chunk_id": str(chunk.id),
        "document_id": str(chunk.document_id),
        "chunk_index": int(chunk.chunk_index) if chunk.chunk_index is not None else None,
        "content": chunk.content or "",
        "page_number": _page_number(chunk),
        "page_index": int(chunk.page_index) if getattr(chunk, "page_index", None) is not None else None,
        "crop": list(chunk.crop) if getattr(chunk, "crop", None) else None,
        "asset_type": str(getattr(chunk, "asset_type", None) or "text"),
        "image_refs": _bounded_refs(getattr(chunk, "image_refs", None)),
        "source_digest": getattr(chunk, "source_digest", None),
        "parser_signature": getattr(chunk, "parser_signature", None) or "",
        "source_schema_version": int(getattr(chunk, "source_schema_version", None) or 1),
    }


def _load_inventory(
    session: Session,
    project_id: uuid.UUID,
    status: str | None,
    limit: int,
) -> dict[str, Any]:
    """Plain inventory rows for one project (runs inside ``run_db_task``)."""
    filters: dict[str, Any] = {"project_id": project_id}
    if status:
        filters["status"] = status
    documents, total = DocumentRepository(session).list_documents(
        page=1, page_size=limit, filters=filters
    )

    # One grouped pass over the listed documents: real chunk counts and the
    # highest page_index (page_count = max(page_index) + 1), falling back to
    # the legacy one-based page_number when page_index is absent.
    aggregates: dict[uuid.UUID, tuple[int, int | None, int | None]] = {}
    document_ids = [doc.id for doc in documents]
    if document_ids:
        rows = session.execute(
            select(
                DocumentChunk.document_id,
                func.count(DocumentChunk.id),
                func.max(DocumentChunk.page_index),
                func.max(DocumentChunk.page_number),
            )
            .where(
                DocumentChunk.document_id.in_(document_ids),
                DocumentChunk.is_deleted.is_(False),
            )
            .group_by(DocumentChunk.document_id)
        ).all()
        for doc_id, count, max_page_index, max_page_number in rows:
            aggregates[doc_id] = (
                int(count or 0),
                int(max_page_index) if max_page_index is not None else None,
                int(max_page_number) if max_page_number is not None else None,
            )

    entries: list[dict[str, Any]] = []
    for doc in documents:
        count, max_page_index, max_page_number = aggregates.get(doc.id, (0, None, None))
        if max_page_index is not None:
            page_count: int | None = max_page_index + 1
        elif max_page_number is not None:
            page_count = max_page_number
        else:
            page_count = None
        entries.append({
            "document_id": str(doc.id),
            "file_name": doc.file_name,
            "status": _status_value(doc.status),
            "chunk_count": count if doc.id in aggregates else int(doc.chunk_count or 0),
            "page_count": page_count,
            "mime_type": doc.mime_type,
        })
    return {"documents": entries, "total": int(total or 0)}


def _load_read(
    session: Session,
    project_id: uuid.UUID,
    *,
    document_id: uuid.UUID | None,
    chunk_id: uuid.UUID | None,
    page_number: int | None,
    offset_chunks: int,
    limit_chunks: int,
) -> dict[str, Any]:
    """Plain chunk rows for one read (runs inside ``run_db_task``).

    Any miss or cross-project mismatch collapses to ``not_in_project`` so a
    caller cannot probe for documents/chunks in other projects.
    """
    doc_repo = DocumentRepository(session)
    chunk_repo = DocumentChunkRepository(session)

    if chunk_id is not None:
        found = chunk_repo.get_chunks_by_ids([chunk_id])
        if not found:
            return {"error": "not_in_project", "chunks": []}
        chunk = found[0]
        document = doc_repo.get_document(chunk.document_id)
        if document is None or document.project_id != project_id:
            return {"error": "not_in_project", "chunks": []}
        if document_id is not None and chunk.document_id != document_id:
            return {"error": "not_in_project", "chunks": []}
        return {
            "error": None,
            "document_id": str(document.id),
            "file_name": document.file_name,
            "chunks": [_chunk_to_plain(chunk)],
        }

    assert document_id is not None  # validated by the handler
    document = doc_repo.get_document(document_id)
    if document is None or document.project_id != project_id:
        return {"error": "not_in_project", "chunks": []}

    if page_number is not None:
        page_chunks = chunk_repo.get_chunks_by_page(document_id, page_number=page_number)
        selected = page_chunks[offset_chunks:offset_chunks + limit_chunks]
    else:
        selected = chunk_repo.get_by_document(
            document_id, skip=offset_chunks, limit=limit_chunks
        )
    return {
        "error": None,
        "document_id": str(document.id),
        "file_name": document.file_name,
        "chunks": [_chunk_to_plain(c) for c in selected],
    }


def _preview_url(chunk: dict[str, Any]) -> str:
    """Derive the source-preview URL from chunk fields, if possible."""
    if not chunk.get("source_digest") or chunk.get("page_index") is None:
        return ""
    try:
        from app.schemas.dto.source import SourceRefResponse
        from app.services.rag.citation_manager import CitationManager

        ref = SourceRefResponse(
            document_id=uuid.UUID(chunk["document_id"]),
            chunk_id=uuid.UUID(chunk["chunk_id"]),
            source_digest=chunk["source_digest"],
            page_index=chunk["page_index"],
            parser_signature=chunk.get("parser_signature") or "",
            crop=tuple(chunk["crop"]) if chunk.get("crop") else None,
            source_schema_version=chunk.get("source_schema_version") or 1,
        )
        return CitationManager.preview_url(ref)
    except Exception:
        logger.debug("document.read: chunk preview_url not derivable", exc_info=True)
        return ""


def _is_image_chunk(chunk: dict[str, Any]) -> bool:
    return "image" in str(chunk.get("asset_type") or "").lower() or bool(chunk.get("image_refs"))


async def document_list_handler(ctx: ToolContext, args: DocumentListArgs) -> ToolResult:
    if ctx.project_id is None:
        return ToolResult(content="document.list requires a project in tool context.", success=False)
    inventory = await run_db_task(
        _load_inventory,
        ctx.project_id,
        args.status,
        args.limit,
        operation="document_list.inventory",
    )
    documents = inventory["documents"]
    if not documents:
        content = "No documents found in the current project."
    else:
        lines = [
            f"Documents in current project ({len(documents)} shown of {inventory['total']}):",
            "document_id | file_name | status | chunks | pages | mime_type",
        ]
        for doc in documents:
            file_name = str(doc["file_name"]).replace("\n", " ").replace("|", "/")
            lines.append(
                f"{doc['document_id']} | {file_name} | {doc['status']} | "
                f"{doc['chunk_count']} | {doc['page_count'] if doc['page_count'] is not None else '-'} | {doc['mime_type']}"
            )
        content = "\n".join(lines)
    return ToolResult(
        content=content,
        metadata={
            "documents": documents,
            "count": len(documents),
            "total": inventory["total"],
            "project_id": str(ctx.project_id),
        },
    )


async def document_read_handler(ctx: ToolContext, args: DocumentReadArgs) -> ToolResult:
    if ctx.project_id is None:
        return ToolResult(content="document.read requires a project in tool context.", success=False)

    document_id = _parse_uuid(args.document_id)
    chunk_id = _parse_uuid(args.chunk_id)
    if args.document_id is not None and document_id is None:
        return ToolResult(content="document.read: invalid document_id.", success=False)
    if args.chunk_id is not None and chunk_id is None:
        return ToolResult(content="document.read: invalid chunk_id.", success=False)
    if chunk_id is None and document_id is None:
        if args.page_number is not None:
            return ToolResult(
                content="document.read: page_number requires document_id; pass document_id (with page_number) or a chunk_id.",
                success=False,
            )
        return ToolResult(
            content="document.read: pass a chunk_id, or a document_id (optionally with page_number).",
            success=False,
        )

    loaded = await run_db_task(
        _load_read,
        ctx.project_id,
        document_id=document_id,
        chunk_id=chunk_id,
        page_number=args.page_number,
        offset_chunks=args.offset_chunks,
        limit_chunks=args.limit_chunks,
        operation="document_read.chunks",
    )
    if loaded.get("error") == "not_in_project":
        return ToolResult(
            content="document.read: requested document/chunk is not in current project.",
            success=False,
        )

    chunks: list[dict[str, Any]] = loaded["chunks"]
    # Sources carry the full source-identity fields (digest/page_index/
    # parser_signature from `_chunk_to_plain`) so downstream evidence
    # preparation (prepare_evidence) accepts read hits directly — e.g. the
    # facet pipeline's exhaustive-evidence loading — instead of rejecting
    # every chunk as an invalid reference. Content stays in the text blocks.
    sources = [
        {
            "chunk_id": c["chunk_id"],
            "document_id": c["document_id"],
            "page_number": c["page_number"],
            "page_index": c["page_index"],
            "crop": c["crop"],
            "asset_type": c["asset_type"],
            "image_refs": c["image_refs"],
            "source_digest": c["source_digest"],
            "parser_signature": c["parser_signature"],
            "source_schema_version": c["source_schema_version"],
        }
        for c in chunks
    ]
    # Image/diagram chunks: surface refs + a derivable preview URL in
    # metadata only — never image bytes/base64 in the text content.
    images = [
        {
            "chunk_id": c["chunk_id"],
            "document_id": c["document_id"],
            "page_number": c["page_number"],
            "asset_type": c["asset_type"],
            "image_refs": c["image_refs"],
            "preview_url": _preview_url(c),
            "crop": c.get("crop"),
        }
        for c in chunks
        if _is_image_chunk(c)
    ]

    if not chunks:
        content = "document.read: no chunks at the requested location."
    else:
        blocks = []
        for c in chunks:
            page = c["page_number"] if c["page_number"] is not None else "?"
            blocks.append(
                f"[chunk_id={c['chunk_id']} document_id={c['document_id']} "
                f"page={page} chunk_index={c['chunk_index']} asset_type={c['asset_type']}]\n"
                f"{c['content']}"
            )
        content = "\n\n".join(blocks)

    return ToolResult(
        content=content,
        sources=sources,
        metadata={
            "chunks": sources,
            "sources": sources,
            "images": images,
            "count": len(chunks),
            "document_id": loaded.get("document_id"),
            "file_name": loaded.get("file_name"),
            "project_id": str(ctx.project_id),
        },
    )


def register_document_read_tools(register) -> None:
    register(ToolDefinition(
        name="document.list",
        description="List the current project's documents with status, chunk count, page count, and mime type.",
        args_model=DocumentListArgs, handler=document_list_handler,
        timeout_s=10.0, mode=ToolMode.MODEL_CALLABLE, read_only=True,
        concurrency_safe=True,
        when_to_use="Use to inventory what documents the project holds before searching, or when the user asks what files exist / how many documents or pages.",
        input_format='{"status": "optional filter", "limit": 50}',
        guideline="Use counts from this inventory, not from search hits, for how-many-documents questions.",
        phase="exploration",
    ))
    register(ToolDefinition(
        name="document.read",
        description="Read specific chunks directly by chunk_id, or by document_id with an optional page_number, in chunk_index order.",
        args_model=DocumentReadArgs, handler=document_read_handler,
        timeout_s=15.0, mode=ToolMode.MODEL_CALLABLE, read_only=True,
        concurrency_safe=True,
        when_to_use="Use to read a specific article/page/chunk in full after search identified where it lives, or to inspect a diagram chunk.",
        input_format='{"document_id": "...", "page_number": 2, "limit_chunks": 5} hoặc {"chunk_id": "..."}',
        guideline="Prefer this over repeated vector searches when the location is known. Quote only what these chunks actually state.",
        note="Kết quả bị chặn theo trang/chunk đã xin; offset_chunks để đọc tiếp các trang dài.",
        phase="exploration",
    ))
