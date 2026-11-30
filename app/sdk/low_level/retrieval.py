"""Low-level retrieval SDK module for Qdrant and knowledge search."""

import asyncio
import logging
import os
import sys
import time
import uuid
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional

from qdrant_client.http.models import FieldCondition, Filter, MatchAny, MatchValue

from app.config.settings import settings
from app.core.database import SessionLocal
from app.core.qdrant import qdrant_manager
from app.core.unit_of_work import UnitOfWork
from app.models.sdk_operation import SDKOperation
from app.rag.embeddings.manager import EmbeddingManager
from app.shared.retrieval_artifacts import (
    RetrievalArtifactWriteError,
    begin_retrieval_artifact,
    complete_retrieval_artifact,
    fail_retrieval_artifact,
)
from app.sdk.types import RetrievalFilters, SearchHit
from app.sdk.utils import flatten, unique

logger = logging.getLogger(__name__)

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


def list_document_summaries() -> list[dict[str, Any]]:
    """Return summary status and fresh, generated summaries for the active project only."""
    project_id = os.environ.get("PROJECT_ID")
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


def log_sdk_operation(
    operation_type: str,
    input_params: Dict[str, Any],
    result_count: Optional[int],
    duration_ms: Optional[int],
    cost_usd: Optional[float] = None
):
    if "pytest" in sys.modules or settings.APP_ENV == "test" or os.environ.get("APP_ENV") == "test":
        return

    task_id_str = os.environ.get("TASK_ID")
    if not task_id_str:
        return
    try:
        task_id = uuid.UUID(task_id_str)
    except Exception:
        return

    turn_number_str = os.environ.get("TURN_NUMBER", "1")
    try:
        turn_number = int(turn_number_str)
    except Exception:
        turn_number = 1

    db = SessionLocal()
    try:
        op = SDKOperation(
            task_id=task_id,
            turn_number=turn_number,
            operation_type=operation_type,
            input_params=input_params,
            result_count=result_count,
            duration_ms=duration_ms,
            cost_usd=Decimal(str(cost_usd)) if cost_usd is not None else None
        )
        db.add(op)
        db.commit()
    except Exception as e:
        logger.error("Error logging SDK operation to database: %s", e)
        db.rollback()
    finally:
        db.close()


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
    project_id_str = os.environ.get("PROJECT_ID")
    if project_id_str:
        try:
            project_id_str = str(uuid.UUID(project_id_str))
        except ValueError as exc:
            raise ValueError("PROJECT_ID must be a valid UUID") from exc

    start_time = time.perf_counter()
    hits: list[SearchHit] = []
    artifact_path: Path | None = None
    artifact_record: dict[str, Any] | None = None
    state_dir_str = os.environ.get("STATE_DIR")
    if state_dir_str:
        run_id = os.environ.get("TASK_ID")
        try:
            turn_id = int(os.environ.get("TURN_NUMBER", "1"))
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
                provider = EmbeddingManager.get_provider(async_mode=False)
                query_vector = provider.embed_text(query)
                query_filter = _build_query_filter(project_id_str, validated_filters)
                results = qdrant_manager.search_vectors(
                    collection_name=settings.QDRANT_COLLECTION_CHUNKS,
                    query_vector=query_vector,
                    limit=limit,
                    score_threshold=0.0,
                    query_filter=query_filter,
                )

                doc_id_to_name = {}
                if project_id_str:
                    db = SessionLocal()
                    try:
                        with UnitOfWork(db, read_only=True) as uow:
                            docs = uow.documents.get_multi(
                                filters={
                                    "project_id": uuid.UUID(project_id_str),
                                    "is_deleted": False,
                                },
                                limit=500,
                            )
                            doc_id_to_name = {str(d.id): d.file_name for d in docs}
                    except Exception as db_err:
                        logger.debug(
                            "Failed to query document names in retrieve via UOW: %s",
                            db_err,
                        )
                    finally:
                        db.close()

                for res in results:
                    payload = res.get("payload", {})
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
                    if not isinstance(result_url, str) or not result_url.startswith(
                        ("https://", "http://")
                    ):
                        result_url = None
                    hits.append(
                        SearchHit(
                            id=str(res.get("embedding_id") or doc_id),
                            title=file_name,
                            content=payload.get("content", ""),
                            url=result_url,
                            score=float(res.get("score", 1.0)),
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
        log_sdk_operation(
            operation_type="retrieve",
            input_params={"query": query, "source": source, "limit": limit},
            result_count=len(hits),
            duration_ms=duration_ms,
        )


async def fanout(
    base_query: str,
    variants: List[str],
    concurrency: int = 12
) -> List[SearchHit]:
    """
    Fan-out: expand a query into variants, retrieve them in parallel, flatten and unique.
    """
    semaphore = asyncio.Semaphore(concurrency)

    async def one_variant(variant: str) -> List[SearchHit]:
        async with semaphore:
            query = variant.format(q=base_query) if "{q}" in variant else f"{variant} {base_query}"
            return await retrieve(query=query, source="index")

    results = await asyncio.gather(*[one_variant(v) for v in variants], return_exceptions=True)

    clean_results = []
    for r in results:
        if isinstance(r, list):
            clean_results.append(r)

    flat = flatten(clean_results)

    seen_ids = set()
    deduped = []
    for hit in flat:
        if hit.id not in seen_ids:
            seen_ids.add(hit.id)
            deduped.append(hit)

    return deduped
