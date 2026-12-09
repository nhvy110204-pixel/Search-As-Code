"""Low-level retrieval SDK module for Qdrant and knowledge search."""

import asyncio
import logging
import os
import sys
import time
import uuid
from contextvars import ContextVar
from contextlib import contextmanager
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


@contextmanager
def sdk_task_context(*, task_id: str, user_id: str, project_id: str, turn_number: int, evidence_dir: str | None = None):
    token = _sdk_task_context.set({
        "task_id": task_id, "user_id": user_id, "project_id": project_id,
        "turn_number": turn_number, "evidence_dir": evidence_dir,
    })
    try:
        yield
    finally:
        _sdk_task_context.reset(token)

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


def _retrieve_index_sync(
    query: str,
    project_id: str | None,
    filters: RetrievalFilters | None,
    limit: int,
) -> list[SearchHit]:
    """Run the blocking embedding, vector, and metadata lookups off the event loop."""
    provider = EmbeddingManager.get_provider(async_mode=False)
    query_vector = provider.embed_text(query)
    query_filter = _build_query_filter(project_id, filters)
    results = hybrid_search_vectors(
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

    doc_id_to_name: dict[str, str] = {}
    if project_id:
        db = SessionLocal()
        try:
            with UnitOfWork(db, read_only=True) as uow:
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
        finally:
            db.close()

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


def log_sdk_operation(
    operation_type: str,
    input_params: Dict[str, Any],
    result_count: Optional[int],
    duration_ms: Optional[int],
    cost_usd: Optional[float] = None
):
    if "pytest" in sys.modules or settings.APP_ENV == "test" or os.environ.get("APP_ENV") == "test":
        return

    context = _sdk_task_context.get() or {}
    task_id_str = context.get("task_id") or os.environ.get("TASK_ID")
    if not task_id_str:
        return
    try:
        task_id = uuid.UUID(task_id_str)
    except Exception:
        return

    turn_number_str = os.environ.get("TURN_NUMBER", "1")
    try:
        turn_number = int(context.get("turn_number", turn_number_str))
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
    except Exception:
        logger.exception("Unable to persist SDK operation telemetry task_id=%s operation=%s", task_id, operation_type)
        SAC_TELEMETRY_ERRORS_TOTAL.labels(operation="write").inc()
        db.rollback()
        if settings.STRICT_TELEMETRY or settings.APP_ENV == "test":
            raise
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
                hits = await asyncio.to_thread(
                    _retrieve_index_sync,
                    query,
                    project_id_str,
                    validated_filters,
                    limit,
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


async def fanout_detailed(
    base_query: str,
    variants: List[str],
    concurrency: int = 12,
    timeout_s: float | None = None,
) -> FanoutOutcome:
    """
    Fan-out with partial-aware status.

    A failed or timed-out variant must not discard hits from successful
    variants, but the result is marked degraded so downstream validation can
    distinguish complete coverage from partial evidence.
    """
    if not variants:
        raise ValueError("variants must not be empty")
    bounded_concurrency = max(1, min(concurrency, 32))
    semaphore = asyncio.Semaphore(bounded_concurrency)

    async def one_variant(variant: str) -> List[SearchHit]:
        async with semaphore:
            query = variant.format(q=base_query) if "{q}" in variant else f"{variant} {base_query}"
            retrieval = retrieve(query=query, source="index")
            if timeout_s is not None:
                return await asyncio.wait_for(retrieval, timeout=timeout_s)
            return await retrieval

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
                *(one_variant(variant) for variant in variants),
                return_exceptions=True,
            )
        finally:
            _fanout_artifact_suppressed.reset(token)

        outcome = build_fanout_outcome(variants, results)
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
    concurrency: int = 12
) -> List[SearchHit]:
    """Backward-compatible fanout returning only the deduplicated hits."""
    outcome = await fanout_detailed(
        base_query,
        variants,
        concurrency=concurrency,
    )
    return outcome.hits
