"""Low-level retrieval SDK module for Qdrant and knowledge search."""

import asyncio
import logging
import os
import re
import sys
import time
import uuid
from contextvars import ContextVar
from contextlib import contextmanager
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional

from qdrant_client.http.models import FieldCondition, Filter, MatchAny, MatchValue

from app.config.settings import settings
from app.core.database import SessionLocal
from app.core.qdrant import qdrant_manager
from app.core.unit_of_work import UnitOfWork
from app.models.sdk_operation import SDKOperation
from app.observability.metrics import SAC_TELEMETRY_ERRORS_TOTAL
from app.rag.embeddings.manager import EmbeddingManager
from app.services.agent.runtime.db import run_db_task
from app.services.rag.hybrid_retrieval import hybrid_search_vectors
from app.shared.retrieval_artifacts import (
    RetrievalArtifactWriteError,
    begin_retrieval_artifact,
    complete_retrieval_artifact,
    fail_retrieval_artifact,
)
from app.sdk.types import FanoutOutcome, RetrievalFilters, SearchHit
from app.sdk.utils import build_fanout_outcome

logger = logging.getLogger(__name__)
_sdk_task_context: ContextVar[dict[str, Any] | None] = ContextVar("sdk_task_context", default=None)
_fanout_artifact_suppressed: ContextVar[bool] = ContextVar(
    "fanout_artifact_suppressed", default=False
)
# Phase 0.5: carries a query vector that was already computed by the fanout
# batch embedding. It is set per variant task so the public ``retrieve``
# signature stays untouched.
_fanout_query_vector: ContextVar[list[float] | None] = ContextVar(
    "fanout_query_vector", default=None
)


@contextmanager
def sdk_task_context(*, task_id: str, user_id: str, project_id: str, turn_number: int, evidence_dir: str | None = None, state_dir: str | None = None):
    # ``state_dir`` (optional, backward-compatible) lets the local
    # sdk.read_spill() resolve this run's spill directory in-process.
    from app.sdk.low_level.spill import reset_state_dir_context, set_state_dir_context

    token = _sdk_task_context.set({
        "task_id": task_id, "user_id": user_id, "project_id": project_id,
        "turn_number": turn_number, "evidence_dir": evidence_dir,
        "state_dir": state_dir,
    })
    spill_token = set_state_dir_context(state_dir) if state_dir else None
    try:
        yield
    finally:
        _sdk_task_context.reset(token)
        if spill_token is not None:
            reset_state_dir_context(spill_token)

MAX_RETRIEVAL_LIMIT = 100


class RetrievalProviderError(RuntimeError):
    """Raised when embedding or vector retrieval fails."""


def _build_query_filter(
    project_id: str | None,
    filters: RetrievalFilters | None,
) -> Filter | None:
    conditions: list[FieldCondition] = []
    if project_id is not None:
        conditions.append(
            FieldCondition(
                key="project_id",
                match=MatchValue(value=project_id),
            )
        )
    if filters is not None:
        if filters.document_id is not None:
            conditions.append(
                FieldCondition(
                    key="document_id",
                    match=MatchValue(value=filters.document_id),
                )
            )
        if filters.asset_type is not None:
            conditions.append(
                FieldCondition(
                    key="asset_type",
                    match=MatchValue(value=filters.asset_type),
                )
            )
        page_numbers = filters.page_number
        if isinstance(page_numbers, int):
            page_indices = [page_numbers - 1]
        elif isinstance(page_numbers, list):
            page_indices = [page_number - 1 for page_number in page_numbers]
        else:
            page_indices = []
        if page_indices:
            page_match = (
                MatchValue(value=page_indices[0])
                if len(page_indices) == 1
                else MatchAny(any=page_indices)
            )
            conditions.append(FieldCondition(key="page_index", match=page_match))
    return Filter(must=conditions) if conditions else None


async def _embed_queries(queries: list[str]) -> list[list[float]]:
    """Embed every query with a single batch provider call.

    The order of the returned vectors matches the order of ``queries``. When
    the configured provider only exposes ``embed_text`` - or when its batch
    call does not return one vector per query - the batch call falls back to
    a per-text loop that still returns exactly one vector per query: a vector
    is never dropped.
    """
    if not queries:
        return []

    provider = EmbeddingManager.get_provider(async_mode=False)
    embed_texts = getattr(provider, "embed_texts", None)
    vectors: list[list[float]] | None = None
    if callable(embed_texts):
        try:
            candidate = list(await asyncio.to_thread(embed_texts, list(queries)) or [])
        except Exception as exc:
            logger.warning("Batch embedding failed: %s", exc)
            candidate = []
        if len(candidate) == len(queries):
            vectors = candidate
        else:
            logger.warning(
                "Batch embedding returned %s vectors for %s queries; "
                "falling back to the single text API",
                len(candidate),
                len(queries),
            )

    if vectors is None:
        embed_text = getattr(provider, "embed_text", None)
        if not callable(embed_text):
            raise RetrievalProviderError(
                "Embedding provider does not support batch embedding"
            )
        vectors = list(
            await asyncio.to_thread(lambda: [embed_text(query) for query in queries])
        )
        if len(vectors) != len(queries):
            raise RetrievalProviderError(
                f"Embedding provider returned {len(vectors)} vectors "
                f"for {len(queries)} queries"
            )
    return vectors


def _search_index_sync(
    query: str,
    query_vector: list[float],
    project_id: str | None,
    filters: RetrievalFilters | None,
    limit: int,
) -> list[dict[str, Any]]:
    """Run the blocking vector search (worker thread)."""
    query_filter = _build_query_filter(project_id, filters)
    return hybrid_search_vectors(
        query=query,
        query_vector=query_vector,
        project_id=project_id,
        limit=limit,
        query_filter=query_filter,
        document_id=filters.document_id if filters else None,
        page_numbers=filters.page_number if filters else None,
        asset_type=filters.asset_type if filters else None,
        qdrant=qdrant_manager,
        collection_name=settings.QDRANT_COLLECTION_CHUNKS,
    )


def _fetch_document_names(session, project_id: str | None) -> dict[str, str]:
    """Resolve the document file names of a project (worker thread)."""
    doc_id_to_name: dict[str, str] = {}
    if not project_id:
        return doc_id_to_name
    try:
        with UnitOfWork(session, read_only=True) as uow:
            documents = uow.documents.get_multi(
                filters={
                    "project_id": uuid.UUID(project_id),
                    "is_deleted": False,
                },
                limit=500,
            )
            doc_id_to_name = {str(document.id): document.file_name for document in documents}
    except Exception as db_err:
        logger.debug(
            "Failed to query document names in retrieve via UOW: %s",
            db_err,
        )
    return doc_id_to_name


def _build_search_hits(
    results: list[dict[str, Any]],
    doc_id_to_name: dict[str, str],
    limit: int,
) -> list[SearchHit]:
    """Turn the raw vector results into the public ``SearchHit`` objects."""
    hits: list[SearchHit] = []
    for result in results:
        payload = result.get("payload", {})
        doc_id = str(payload.get("document_id") or "")
        file_name = (
            doc_id_to_name.get(doc_id)
            or payload.get("title")
            or f"Tài liệu (Chunk {payload.get('chunk_index', 0)})"
        )
        page_index = payload.get("page_index")
        page_num = (
            page_index + 1
            if type(page_index) is int and page_index >= 0
            else payload.get("page_number")
        )

        result_url = payload.get("url")
        if not isinstance(result_url, str) or not result_url.startswith(("https://", "http://")):
            result_url = None
        hits.append(
            SearchHit(
                id=str(result.get("embedding_id") or doc_id),
                title=file_name,
                content=payload.get("content", ""),
                url=result_url,
                score=float(result.get("score", 1.0)),
                metadata={
                    "document_id": doc_id,
                    "project_id": payload.get("project_id"),
                    "chunk_index": payload.get("chunk_index"),
                    "chunk_id": payload.get("chunk_id"),
                    "source_digest": payload.get("source_digest"),
                    "page_index": page_index,
                    "page_number": page_num,
                    "crop": payload.get("crop"),
                    "parser_signature": payload.get("parser_signature"),
                    "asset_type": payload.get("asset_type"),
                    "image_refs": payload.get("image_refs"),
                    "source_schema_version": payload.get("source_schema_version"),
                    "file_name": file_name,
                },
            )
        )
    return hits[:limit]


async def _retrieve_index_async(
    query: str,
    project_id: str | None,
    filters: RetrievalFilters | None,
    limit: int,
    query_vector: list[float] | None = None,
) -> list[SearchHit]:
    """Embed, search and resolve the metadata without blocking the event loop."""
    if query_vector is None:
        query_vector = (await _embed_queries([query]))[0]

    raw_results = await asyncio.to_thread(
        _search_index_sync,
        query,
        query_vector,
        project_id,
        filters,
        limit,
    )

    try:
        doc_id_to_name = await run_db_task(
            _fetch_document_names,
            project_id,
            operation="sdk.document_names",
            session_factory=SessionLocal,
        )
    except Exception as db_err:
        # The document name lookup is a best effort enrichment - a failure
        # must not fail the retrieval itself.
        logger.debug("Failed to query document names in retrieve via UOW: %s", db_err)
        doc_id_to_name = {}

    return _build_search_hits(raw_results, doc_id_to_name, limit)


def list_document_summaries() -> list[dict[str, Any]]:
    """Return summary status and fresh, generated summaries for the active project only."""
    context = _sdk_task_context.get() or {}
    project_id = context.get("project_id") or os.environ.get("PROJECT_ID")
    if not project_id:
        raise ValueError("PROJECT_ID is required to list document summaries")
    try:
        project_uuid = uuid.UUID(project_id)
    except ValueError as exc:
        raise ValueError("PROJECT_ID must be a valid UUID") from exc

    started_at = time.perf_counter()
    summaries: list[dict[str, Any]] = []
    db = SessionLocal()
    try:
        with UnitOfWork(db, read_only=True) as uow:
            documents = uow.documents.get_multi(
                filters={"project_id": project_uuid, "is_deleted": False},
                limit=500,
            )
            for document in documents:
                processing = document.processing_metadata
                processing = processing if isinstance(processing, dict) else {}
                document_status = getattr(document.status, "value", document.status)
                summary_metadata = processing.get("summary")
                summary_metadata = (
                    summary_metadata if isinstance(summary_metadata, dict) else {}
                )
                parser_metadata = processing.get("parser")
                parser_metadata = (
                    parser_metadata if isinstance(parser_metadata, dict) else {}
                )
                summary_text = processing.get("global_summary")
                status = summary_metadata.get("status", "missing")
                source_digest = summary_metadata.get("source_digest")
                current_digest = parser_metadata.get("source_hash")
                if document_status not in {"ready", "partially_available"}:
                    status = "stale"
                elif status == "generated":
                    if (
                        not isinstance(summary_text, str)
                        or not summary_text.strip()
                        or not isinstance(source_digest, str)
                        or source_digest != current_digest
                    ):
                        status = "stale"
                elif status not in {"placeholder", "failed", "stale"}:
                    status = "stale" if summary_text else "missing"

                file_name = str(document.file_name or "Document")
                title = file_name.replace("\\", "/").rsplit("/", 1)[-1] or "Document"
                summaries.append(
                    {
                        "document_id": str(document.id),
                        "title": title,
                        "status": status,
                        "summary": (
                            summary_text.strip()
                            if status == "generated"
                            and isinstance(summary_text, str)
                            else None
                        ),
                    }
                )
    finally:
        db.close()

    summaries.sort(key=lambda item: (item["title"].casefold(), item["document_id"]))
    log_sdk_operation(
        operation_type="list_document_summaries",
        input_params={"project_id": str(project_uuid)},
        result_count=len(summaries),
        duration_ms=int((time.perf_counter() - started_at) * 1000),
    )
    return summaries


_MARKDOWN_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_BOLD_HEADING_LINE = re.compile(r"^(\*\*|__)(.+?)\1\s*$")
# Article/chapter headings in converted legal documents appear inline
# mid-paragraph and share lines with body text, e.g.
# "## **Điều 2. Phạm vi áp dụng** Nội quy lao động áp dụng..." or
# "**Điều 10.** **_Nghỉ việc riêng có lương_** Người lao động...".
# A token scan (not line-based) with a bold/heading anchor extracts them
# wherever they occur; the title capture stops at the closing bold marker.
_OUTLINE_TOKEN = re.compile(
    r"(?i)(?:^|#{1,6}\s*|\*\*|__)\s*"
    r"(?:điều\s+(\d{1,3})\s*[.:–—-]?[\s*_]*([^\*\n_]{3,140}?)(?=\*\*|__|_|\n|$|#{1,6}\s)"
    r"|(chương\s+[ivx\d]+[^\*\n]{0,120}?)(?=\*\*|\n|$))",
    re.MULTILINE,
)
_MAX_OUTLINE_HEADING_CHARS = 160


def _clean_outline_title(raw: str) -> str:
    title = raw.strip()
    title = title.strip("*_").strip()
    title = re.sub(r"\*\*(.+?)\*\*", r"\1", title)
    title = re.sub(r"__(.+?)__", r"\1", title)
    title = title.strip("*_").strip()
    return " ".join(title.split())


def _extract_outline_headings(content: str) -> list[dict[str, Any]]:
    """Extract headings from chunk text in document order.

    Article (``Điều N.``) and chapter (``CHƯƠNG ...``) headings are found
    anywhere in the text; generic markdown/bold headings fall back to
    line-based extraction and are skipped on lines that already yielded an
    article/chapter heading (avoids body-contaminated duplicates).
    """
    text = content or ""
    positioned: list[tuple[int, dict[str, Any]]] = []
    article_lines: set[int] = set()
    for match in _OUTLINE_TOKEN.finditer(text):
        # The match may start at a preceding bold marker (``**\nĐiều 7...``);
        # attribute the heading to the line where its keyword starts.
        keyword_start = match.start(1) if match.group(1) else match.start(3)
        line_no = text.count("\n", 0, keyword_start)
        if match.group(1):  # Điều N. <title>
            title = _clean_outline_title(match.group(2) or "")
            if title:
                positioned.append((match.start(), {
                    "title": f"Điều {match.group(1)}. {title}",
                    "level": 1,
                }))
                article_lines.add(line_no)
        elif match.group(3):  # CHƯƠNG ...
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
            # Long titles are body text glued onto a heading line, not headings.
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
    """Persist heading-bearing chunks as this turn's retrieval artifact.

    Mirrors ``retrieve``'s artifact contract (run/turn-scoped, suppressed
    inside fanout). Outside a task context (direct API/tests) this is a
    no-op and ``document_outline`` stays a pure read.
    """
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
    """Return the deterministic heading outline for documents in the active project.

    Whole-document, counting and listing questions cannot be answered from
    top-k vector hits alone; this scans stored chunks in document order and
    extracts markdown/article/bold headings with their page locator. Within
    a task turn it also persists the heading-bearing chunks as the turn's
    retrieval artifact (same contract as ``retrieve``), so counted/listed
    headings remain citable evidence for the finalizer.
    """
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
    # Snapshot evidence hits for chunks that carry headings, taken inside
    # the UoW block (ORM instances expire on close). Persisted as a normal
    # retrieval artifact below so whole-document answers can cite the
    # heading-bearing chunks instead of refusing for lack of evidence.
    heading_hits: list[dict[str, Any]] = []
    db = SessionLocal()
    try:
        with UnitOfWork(db, read_only=True) as uow:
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
                                # Deterministic heading scan, not similarity:
                                # a fixed score marks "selected by structure".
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


def _resolve_sdk_operation_context() -> tuple[uuid.UUID, int] | None:
    """Resolve the task/turn a telemetry row belongs to.

    Returns ``None`` when telemetry must not be recorded (tests, missing task
    id, invalid task id).
    """
    if "pytest" in sys.modules or settings.APP_ENV == "test" or os.environ.get("APP_ENV") == "test":
        return None

    context = _sdk_task_context.get() or {}
    task_id_str = context.get("task_id") or os.environ.get("TASK_ID")
    if not task_id_str:
        return None
    try:
        task_id = uuid.UUID(task_id_str)
    except Exception:
        return None

    turn_number_str = os.environ.get("TURN_NUMBER", "1")
    try:
        turn_number = int(context.get("turn_number", turn_number_str))
    except Exception:
        turn_number = 1
    return task_id, turn_number


def _write_sdk_operation(
    session,
    task_id: uuid.UUID,
    turn_number: int,
    operation_type: str,
    input_params: Dict[str, Any],
    result_count: Optional[int],
    duration_ms: Optional[int],
    cost_usd: Optional[float],
) -> None:
    op = SDKOperation(
        task_id=task_id,
        turn_number=turn_number,
        operation_type=operation_type,
        input_params=input_params,
        result_count=result_count,
        duration_ms=duration_ms,
        cost_usd=Decimal(str(cost_usd)) if cost_usd is not None else None
    )
    session.add(op)
    session.commit()


def log_sdk_operation(
    operation_type: str,
    input_params: Dict[str, Any],
    result_count: Optional[int],
    duration_ms: Optional[int],
    cost_usd: Optional[float] = None
):
    """Persist one SDK operation telemetry row (blocking, sync callers)."""
    resolved = _resolve_sdk_operation_context()
    if resolved is None:
        return
    task_id, turn_number = resolved

    db = SessionLocal()
    try:
        _write_sdk_operation(
            db,
            task_id,
            turn_number,
            operation_type,
            input_params,
            result_count,
            duration_ms,
            cost_usd,
        )
    except Exception:
        logger.exception("Unable to persist SDK operation telemetry task_id=%s operation=%s", task_id, operation_type)
        SAC_TELEMETRY_ERRORS_TOTAL.labels(operation="write").inc()
        db.rollback()
        if settings.STRICT_TELEMETRY or settings.APP_ENV == "test":
            raise
    finally:
        db.close()


async def log_sdk_operation_async(
    operation_type: str,
    input_params: Dict[str, Any],
    result_count: Optional[int],
    duration_ms: Optional[int],
    cost_usd: Optional[float] = None
):
    """Persist one SDK operation telemetry row off the event loop."""
    resolved = _resolve_sdk_operation_context()
    if resolved is None:
        return
    task_id, turn_number = resolved

    def _task(session) -> None:
        try:
            _write_sdk_operation(
                session,
                task_id,
                turn_number,
                operation_type,
                input_params,
                result_count,
                duration_ms,
                cost_usd,
            )
        except Exception:
            logger.exception("Unable to persist SDK operation telemetry task_id=%s operation=%s", task_id, operation_type)
            SAC_TELEMETRY_ERRORS_TOTAL.labels(operation="write").inc()
            session.rollback()
            if settings.STRICT_TELEMETRY or settings.APP_ENV == "test":
                raise

    await run_db_task(
        _task,
        operation="sdk.log_operation",
        session_factory=SessionLocal,
    )


async def retrieve(
    query: str,
    source: str = "index",   # Default to index for MVP. "web" is disabled.
    limit: int = 10,
    filters: RetrievalFilters | dict[str, Any] | None = None,
) -> List[SearchHit]:
    """Atomic single-source retrieval. Queries Qdrant or simulated web search."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_RETRIEVAL_LIMIT:
        raise ValueError(f"limit must be an integer between 1 and {MAX_RETRIEVAL_LIMIT}")
    if not isinstance(source, str) or source not in {"index", "embedding_store", "web"}:
        raise ValueError("source must be index, embedding_store, or web")
    validated_filters = (
        filters
        if isinstance(filters, RetrievalFilters)
        else RetrievalFilters.model_validate(filters)
        if filters is not None
        else None
    )
    context = _sdk_task_context.get() or {}
    project_id_str = context.get("project_id") or os.environ.get("PROJECT_ID")
    if project_id_str:
        try:
            project_id_str = str(uuid.UUID(project_id_str))
        except ValueError as exc:
            raise ValueError("PROJECT_ID must be a valid UUID") from exc

    start_time = time.perf_counter()
    hits: list[SearchHit] = []
    artifact_path: Path | None = None
    artifact_record: dict[str, Any] | None = None
    state_dir_str = (
        context.get("evidence_dir")
        or os.environ.get("SAC_EVIDENCE_DIR")
        or os.environ.get("STATE_DIR")
    )
    if state_dir_str and not _fanout_artifact_suppressed.get():
        run_id = context.get("task_id") or os.environ.get("TASK_ID")
        try:
            turn_id = int(context.get("turn_number", os.environ.get("TURN_NUMBER", "1")))
        except ValueError as exc:
            raise ValueError("TURN_NUMBER must be a positive integer") from exc
        if not run_id or turn_id < 1:
            raise ValueError("TASK_ID and a positive TURN_NUMBER are required for retrieval artifacts")
        artifact_path, artifact_record = begin_retrieval_artifact(
            Path(state_dir_str),
            run_id,
            turn_id,
        )

    try:
        try:
            # Check source. Web search is temporarily disabled for MVP.
            effective_source = "index" if source == "web" else source

            if effective_source in {"index", "embedding_store"}:
                hits = await _retrieve_index_async(
                    query,
                    project_id_str,
                    validated_filters,
                    limit,
                    query_vector=_fanout_query_vector.get(),
                )
            hits = hits[:limit]
        except Exception as exc:
            if artifact_path is not None and artifact_record is not None:
                fail_retrieval_artifact(
                    artifact_path,
                    artifact_record,
                    type(exc).__name__,
                )
            raise RetrievalProviderError("Retrieval provider failed.") from exc

        if artifact_path is not None and artifact_record is not None:
            hits_data = [
                {
                    "id": hit.id,
                    "title": hit.title,
                    "content": hit.content,
                    "url": hit.url,
                    "score": hit.score,
                    "metadata": hit.metadata,
                }
                for hit in hits
            ]
            complete_retrieval_artifact(artifact_path, artifact_record, hits_data)
        return hits
    except RetrievalArtifactWriteError:
        raise
    finally:
        duration_ms = int((time.perf_counter() - start_time) * 1000)
        await log_sdk_operation_async(
            operation_type="retrieve",
            input_params={"query": query, "source": source, "limit": limit},
            result_count=len(hits),
            duration_ms=duration_ms,
        )


def _fanout_artifact_target() -> tuple[Path, str, int] | None:
    context = _sdk_task_context.get() or {}
    state_dir_str = (
        context.get("evidence_dir")
        or os.environ.get("SAC_EVIDENCE_DIR")
        or os.environ.get("STATE_DIR")
    )
    if not state_dir_str:
        return None
    run_id = context.get("task_id") or os.environ.get("TASK_ID")
    try:
        turn_id = int(context.get("turn_number", os.environ.get("TURN_NUMBER", "1")))
    except ValueError as exc:
        raise ValueError("TURN_NUMBER must be a positive integer") from exc
    if not run_id or turn_id < 1:
        raise ValueError("TASK_ID and a positive TURN_NUMBER are required for retrieval artifacts")
    return Path(state_dir_str), str(run_id), turn_id


def _resolve_variant_query(variant: str, base_query: str) -> str:
    """Turn a variant template into the final query string."""
    return variant.format(q=base_query) if "{q}" in variant else f"{variant} {base_query}"


def _resolve_fanout_concurrency(concurrency: int | None) -> int:
    """Resolve the effective fanout concurrency.

    ``settings.SDK_FANOUT_MAX_CONCURRENCY`` is the **default**, the hard cap is
    ``settings.SDK_FANOUT_REQUEST_MAX_CONCURRENCY`` - a caller that asks for
    more concurrency must not be throttled below the value it requested.
    """
    requested = (
        settings.SDK_FANOUT_MAX_CONCURRENCY if concurrency is None else int(concurrency)
    )
    return max(1, min(requested, settings.SDK_FANOUT_REQUEST_MAX_CONCURRENCY))


async def fanout_detailed(
    base_query: str,
    variants: List[str],
    concurrency: int | None = None,
    timeout_s: float | None = None,
    limit_per_variant: int | None = None,
    top_k: int | None = None,
) -> FanoutOutcome:
    """
    Fan-out with partial-aware status.

    A failed or timed-out variant must not discard hits from successful
    variants, but the result is marked degraded so downstream validation can
    distinguish complete coverage from partial evidence.

    Phase 0.5: every variant is embedded with a single batch provider call,
    each variant has its own timeout and result limit, and the deduplicated
    result is capped to ``top_k``.
    """
    if not variants:
        raise ValueError("variants must not be empty")

    # SDK_FANOUT_MAX_CONCURRENCY is the *default*; the hard cap stays the
    # request bound (32) so a caller that asks for more concurrency is not
    # silently throttled below the value it requested.
    bounded_concurrency = _resolve_fanout_concurrency(concurrency)
    semaphore = asyncio.Semaphore(bounded_concurrency)

    effective_timeout = (
        settings.SDK_FANOUT_VARIANT_TIMEOUT_S if timeout_s is None else float(timeout_s)
    )
    effective_limit = (
        settings.SDK_FANOUT_LIMIT_PER_VARIANT
        if limit_per_variant is None
        else int(limit_per_variant)
    )
    effective_limit = max(1, min(effective_limit, MAX_RETRIEVAL_LIMIT))
    effective_top_k = settings.SDK_FANOUT_TOP_K if top_k is None else int(top_k)

    queries = [_resolve_variant_query(variant, base_query) for variant in variants]

    # One batch embedding call for every variant instead of one call per
    # variant. If the batch call fails the variants fall back to their own
    # embedding so a provider error degrades the variants instead of failing
    # the whole fanout.
    vectors: list[list[float] | None] = [None] * len(variants)
    try:
        vectors = list(await _embed_queries(queries))
    except Exception as exc:
        logger.warning(
            "Fanout batch embedding failed; falling back to per-variant embedding: %s",
            exc,
        )

    async def one_variant(
        variant: str,
        query: str,
        query_vector: list[float] | None,
    ) -> List[SearchHit]:
        async with semaphore:
            token = _fanout_query_vector.set(query_vector)
            try:
                retrieval = retrieve(query=query, source="index", limit=effective_limit)
                if effective_timeout is not None and effective_timeout > 0:
                    return await asyncio.wait_for(retrieval, timeout=effective_timeout)
                return await retrieval
            finally:
                _fanout_query_vector.reset(token)

    artifact_target = _fanout_artifact_target()
    artifact_path: Path | None = None
    artifact_record: dict[str, Any] | None = None
    if artifact_target is not None:
        artifact_path, artifact_record = begin_retrieval_artifact(*artifact_target)

    try:
        # Variant retrievals are folded into one aggregate artifact. Suppress
        # their individual artifacts so a single failed variant cannot make
        # load_turn_evidence reject evidence produced by its siblings.
        token = _fanout_artifact_suppressed.set(True)
        try:
            results = await asyncio.gather(
                *(
                    one_variant(variant, query, query_vector)
                    for variant, query, query_vector in zip(variants, queries, vectors)
                ),
                return_exceptions=True,
            )
        finally:
            _fanout_artifact_suppressed.reset(token)

        outcome = build_fanout_outcome(variants, results)
        if effective_top_k > 0 and len(outcome.hits) > effective_top_k:
            # Keep the best hits only, after the deduplication.
            ranked = sorted(
                outcome.hits, key=lambda hit: hit.score, reverse=True
            )[:effective_top_k]
            outcome = replace(outcome, hits=ranked)
        if artifact_path is not None and artifact_record is not None:
            complete_retrieval_artifact(
                artifact_path,
                artifact_record,
                [hit.model_dump(mode="json") for hit in outcome.hits],
                status=outcome.status,
                variant_status=outcome.variant_status,
                degraded=outcome.degraded,
                total_before_dedup=outcome.total_before_dedup,
                # A fully failed fanout is a provider error, not a malformed
                # artifact, so downstream validation reports it as such.
                error_type="fanout_failed" if outcome.status == "failed" else None,
            )
        return outcome
    except RetrievalArtifactWriteError:
        raise
    except Exception as exc:
        if artifact_path is not None and artifact_record is not None:
            fail_retrieval_artifact(
                artifact_path,
                artifact_record,
                type(exc).__name__,
            )
        raise


async def fanout(
    base_query: str,
    variants: List[str],
    concurrency: int | None = None
) -> List[SearchHit]:
    """Backward-compatible fanout returning only the deduplicated hits."""
    outcome = await fanout_detailed(
        base_query,
        variants,
        concurrency=concurrency,
    )
    return outcome.hits
