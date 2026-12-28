"""Vector/hybrid search and document summary retrieval for the retrieval SDK."""
from __future__ import annotations

import asyncio
import logging
import os
import sys
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, List

from qdrant_client.http.models import FieldCondition, Filter, MatchAny, MatchValue

from app.config.settings import settings
from app.core.database import SessionLocal
from app.core.qdrant import qdrant_manager
from app.core.unit_of_work import UnitOfWork
from app.rag.embeddings.manager import EmbeddingManager
from app.sdk.types import RetrievalFilters, SearchHit
from app.services.agent.runtime.db import run_db_task
from app.services.rag.hybrid_retrieval import hybrid_search_vectors
from app.shared.retrieval_artifacts import (
    RetrievalArtifactWriteError,
    begin_retrieval_artifact,
    complete_retrieval_artifact,
    fail_retrieval_artifact,
)

logger = logging.getLogger(__name__)
_sdk_task_context: ContextVar[dict[str, Any] | None] = ContextVar("sdk_task_context", default=None)
_fanout_artifact_suppressed: ContextVar[bool] = ContextVar(
    "fanout_artifact_suppressed", default=False
)
_fanout_query_vector: ContextVar[list[float] | None] = ContextVar(
    "fanout_query_vector", default=None
)

MAX_RETRIEVAL_LIMIT = 100


def _facade():
    return sys.modules.get("app.sdk.low_level.retrieval")


@contextmanager
def sdk_task_context(*, task_id: str, user_id: str, project_id: str, turn_number: int, evidence_dir: str | None = None, state_dir: str | None = None):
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
    """Embed every query with a single batch provider call."""
    if not queries:
        return []

    facade = _facade()
    embedding_mgr = getattr(facade, "EmbeddingManager", EmbeddingManager) if facade else EmbeddingManager
    provider = embedding_mgr.get_provider(async_mode=False)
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
    facade = _facade()
    qdrant = getattr(facade, "qdrant_manager", qdrant_manager) if facade else qdrant_manager
    search_fn = getattr(facade, "hybrid_search_vectors", hybrid_search_vectors) if facade else hybrid_search_vectors
    query_filter = _build_query_filter(project_id, filters)
    return search_fn(
        query=query,
        query_vector=query_vector,
        project_id=project_id,
        limit=limit,
        query_filter=query_filter,
        document_id=filters.document_id if filters else None,
        page_numbers=filters.page_number if filters else None,
        asset_type=filters.asset_type if filters else None,
        qdrant=qdrant,
        collection_name=settings.QDRANT_COLLECTION_CHUNKS,
    )


def _fetch_document_names(session, project_id: str | None) -> dict[str, str]:
    """Resolve the document file names of a project (worker thread)."""
    doc_id_to_name: dict[str, str] = {}
    if not project_id:
        return doc_id_to_name
    facade = _facade()
    uow_cls = getattr(facade, "UnitOfWork", UnitOfWork) if facade else UnitOfWork
    try:
        with uow_cls(session, read_only=True) as uow:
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
    facade = _facade()
    embed_fn = getattr(facade, "_embed_queries", _embed_queries) if facade else _embed_queries
    search_sync_fn = getattr(facade, "_search_index_sync", _search_index_sync) if facade else _search_index_sync
    run_db_fn = getattr(facade, "run_db_task", run_db_task) if facade else run_db_task
    session_local = getattr(facade, "SessionLocal", SessionLocal) if facade else SessionLocal

    if query_vector is None:
        query_vector = (await embed_fn([query]))[0]

    raw_results = await asyncio.to_thread(
        search_sync_fn,
        query,
        query_vector,
        project_id,
        filters,
        limit,
    )

    try:
        doc_id_to_name = await run_db_fn(
            _fetch_document_names,
            project_id,
            operation="sdk.document_names",
            session_factory=session_local,
        )
    except Exception as db_err:
        logger.debug("Failed to query document names in retrieve via UOW: %s", db_err)
        doc_id_to_name = {}

    return _build_search_hits(raw_results, doc_id_to_name, limit)


def list_document_summaries() -> list[dict[str, Any]]:
    """Return summary status and fresh, generated summaries for the active project only."""
    from app.sdk.low_level.retrieval_fanout import log_sdk_operation

    facade = _facade()
    session_local = getattr(facade, "SessionLocal", SessionLocal) if facade else SessionLocal
    uow_cls = getattr(facade, "UnitOfWork", UnitOfWork) if facade else UnitOfWork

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
    db = session_local()
    try:
        with uow_cls(db, read_only=True) as uow:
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


async def retrieve(
    query: str,
    source: str = "index",
    limit: int = 10,
    filters: RetrievalFilters | dict[str, Any] | None = None,
) -> List[SearchHit]:
    """Atomic single-source retrieval. Queries Qdrant or simulated web search."""
    from app.sdk.low_level.retrieval_fanout import log_sdk_operation_async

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
