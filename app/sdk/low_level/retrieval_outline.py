"""Document outline extraction and persistence helpers for the retrieval SDK."""
from __future__ import annotations

import os
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from app.core.database import SessionLocal
from app.core.unit_of_work import UnitOfWork
from app.shared.retrieval_artifacts import (
    begin_retrieval_artifact,
    complete_retrieval_artifact,
)

_MARKDOWN_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_BOLD_HEADING_LINE = re.compile(r"^(\*\*|__)(.+?)\1\s*$")
_OUTLINE_TOKEN = re.compile(
    r"(?i)(?:^|#{1,6}\s*|\*\*|__)\s*"
    r"(?:điều\s+(\d{1,3})\s*[.:–—-]?[\s*_]*([^\*\n_]{3,140}?)(?=\*\*|__|_|\n|$|#{1,6}\s)"
    r"|(chương\s+[ivx\d]+[^\*\n]{0,120}?)(?=\*\*|\n|$))",
    re.MULTILINE,
)
_MAX_OUTLINE_HEADING_CHARS = 160


def _facade():
    return sys.modules.get("app.sdk.low_level.retrieval")


def _clean_outline_title(raw: str) -> str:
    title = raw.strip()
    title = title.strip("*_").strip()
    title = re.sub(r"\*\*(.+?)\*\*", r"\1", title)
    title = re.sub(r"__(.+?)__", r"\1", title)
    title = title.strip("*_").strip()
    return " ".join(title.split())


def _extract_outline_headings(content: str) -> list[dict[str, Any]]:
    """Extract headings from chunk text in document order."""
    text = content or ""
    positioned: list[tuple[int, dict[str, Any]]] = []
    article_lines: set[int] = set()
    for match in _OUTLINE_TOKEN.finditer(text):
        keyword_start = match.start(1) if match.group(1) else match.start(3)
        line_no = text.count("\n", 0, keyword_start)
        if match.group(1):
            title = _clean_outline_title(match.group(2) or "")
            if title:
                positioned.append((match.start(), {
                    "title": f"Điều {match.group(1)}. {title}",
                    "level": 1,
                }))
                article_lines.add(line_no)
        elif match.group(3):
            title = _clean_outline_title(match.group(3))
            if title:
                positioned.append((match.start(), {"title": title, "level": 1}))
                article_lines.add(line_no)

    offset = 0
    for line_no, line in enumerate(text.splitlines(keepends=True)):
        line_start = offset
        offset += len(line)
        if line_no in article_lines:
            continue
        stripped = line.strip()
        if not stripped:
            continue
        markdown_match = _MARKDOWN_HEADING.match(stripped)
        if markdown_match:
            title = _clean_outline_title(markdown_match.group(2))
            if title and len(title) <= _MAX_OUTLINE_HEADING_CHARS:
                positioned.append((line_start, {
                    "title": title,
                    "level": len(markdown_match.group(1)),
                }))
            continue
        bold_match = _BOLD_HEADING_LINE.match(stripped)
        if bold_match:
            title = _clean_outline_title(bold_match.group(2))
            if title and len(title) <= _MAX_OUTLINE_HEADING_CHARS:
                positioned.append((line_start, {"title": title, "level": 2}))

    positioned.sort(key=lambda item: item[0])
    return [heading for _, heading in positioned]


def _persist_outline_evidence(hits_data: list[dict[str, Any]]) -> None:
    """Persist heading-bearing chunks as this turn's retrieval artifact."""
    from app.sdk.low_level.retrieval_search import (
        _fanout_artifact_suppressed,
        _sdk_task_context,
    )

    if not hits_data or _fanout_artifact_suppressed.get():
        return
    context = _sdk_task_context.get() or {}
    state_dir_str = (
        context.get("evidence_dir")
        or os.environ.get("SAC_EVIDENCE_DIR")
        or os.environ.get("STATE_DIR")
    )
    if not state_dir_str:
        return
    run_id = context.get("task_id") or os.environ.get("TASK_ID")
    if not run_id:
        return
    try:
        turn_id = int(context.get("turn_number", os.environ.get("TURN_NUMBER", "1")))
    except ValueError as exc:
        raise ValueError("TURN_NUMBER must be a positive integer") from exc
    if turn_id < 1:
        raise ValueError("TURN_NUMBER must be a positive integer")
    artifact_path, artifact_record = begin_retrieval_artifact(
        Path(state_dir_str),
        str(run_id),
        turn_id,
    )
    complete_retrieval_artifact(artifact_path, artifact_record, hits_data)


def document_outline(
    document_id: str | None = None,
    limit: int = 200,
) -> list[dict[str, Any]]:
    """Return the deterministic heading outline for documents in the active project."""
    from app.sdk.low_level.retrieval_fanout import log_sdk_operation
    from app.sdk.low_level.retrieval_search import _sdk_task_context

    facade = _facade()
    session_local = getattr(facade, "SessionLocal", SessionLocal) if facade else SessionLocal
    uow_cls = getattr(facade, "UnitOfWork", UnitOfWork) if facade else UnitOfWork

    context = _sdk_task_context.get() or {}
    project_id = context.get("project_id") or os.environ.get("PROJECT_ID")
    if not project_id:
        raise ValueError("PROJECT_ID is required to list a document outline")
    try:
        project_uuid = uuid.UUID(project_id)
    except ValueError as exc:
        raise ValueError("PROJECT_ID must be a valid UUID") from exc
    requested_document_uuid: uuid.UUID | None = None
    if document_id:
        try:
            requested_document_uuid = uuid.UUID(str(document_id))
        except ValueError as exc:
            raise ValueError("document_id must be a valid UUID") from exc
    heading_limit = max(1, min(int(limit or 200), 1000))

    started_at = time.perf_counter()
    outlines: list[dict[str, Any]] = []
    heading_hits: list[dict[str, Any]] = []
    db = session_local()
    try:
        with uow_cls(db, read_only=True) as uow:
            if requested_document_uuid is not None:
                document = uow.documents.get(requested_document_uuid)
                if (
                    document is None
                    or document.is_deleted
                    or document.project_id != project_uuid
                ):
                    raise ValueError("document_id is not in the active project")
                documents = [document]
            else:
                documents = uow.documents.get_multi(
                    filters={"project_id": project_uuid, "is_deleted": False},
                    limit=500,
                )
            for document in documents:
                headings: list[dict[str, Any]] = []
                seen: set[tuple[str, int | None]] = set()
                hit_chunk_ids: set[str] = set()
                chunks = uow.document_chunks.get_by_document(
                    document.id, skip=0, limit=10000
                )
                for chunk in chunks:
                    page_number = (
                        chunk.page_index + 1
                        if isinstance(chunk.page_index, int)
                        else None
                    )
                    for heading in _extract_outline_headings(chunk.content or ""):
                        key = (heading["title"].casefold(), page_number)
                        if key in seen:
                            continue
                        seen.add(key)
                        headings.append({
                            "title": heading["title"],
                            "level": heading["level"],
                            "page_number": page_number,
                            "chunk_id": str(chunk.id),
                        })
                        if str(chunk.id) not in hit_chunk_ids:
                            hit_chunk_ids.add(str(chunk.id))
                            heading_hits.append({
                                "id": str(chunk.embedding_id or chunk.id),
                                "title": str(document.file_name or "Document"),
                                "content": chunk.content or "",
                                "url": None,
                                "score": 1.0,
                                "metadata": {
                                    "document_id": str(document.id),
                                    "project_id": str(project_uuid),
                                    "chunk_index": chunk.chunk_index,
                                    "chunk_id": str(chunk.id),
                                    "source_digest": chunk.source_digest,
                                    "page_index": chunk.page_index,
                                    "page_number": page_number,
                                    "crop": chunk.crop,
                                    "parser_signature": chunk.parser_signature,
                                    "asset_type": chunk.asset_type,
                                    "image_refs": list(chunk.image_refs or []),
                                    "source_schema_version": chunk.source_schema_version,
                                    "file_name": str(document.file_name or "Document"),
                                },
                            })
                        if len(headings) >= heading_limit:
                            break
                    if len(headings) >= heading_limit:
                        break
                file_name = str(document.file_name or "Document")
                outlines.append({
                    "document_id": str(document.id),
                    "title": file_name.replace("\\", "/").rsplit("/", 1)[-1] or "Document",
                    "headings": headings,
                })
    finally:
        db.close()

    outlines.sort(key=lambda item: item["title"].casefold())
    _persist_outline_evidence(heading_hits)
    log_sdk_operation(
        operation_type="document_outline",
        input_params={
            "project_id": str(project_uuid),
            "document_id": str(requested_document_uuid) if requested_document_uuid else None,
        },
        result_count=sum(len(item["headings"]) for item in outlines),
        duration_ms=int((time.perf_counter() - started_at) * 1000),
    )
    return outlines
