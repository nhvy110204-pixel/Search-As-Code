"""Multi-query fanout and SDK operation telemetry for the retrieval SDK."""
from __future__ import annotations

import asyncio
import logging
import os
import sys
import uuid
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config.settings import settings
from app.core.database import SessionLocal
from app.models.sdk_operation import SDKOperation
from app.observability.metrics import SAC_TELEMETRY_ERRORS_TOTAL
from app.sdk.low_level.retrieval_search import (
    MAX_RETRIEVAL_LIMIT,
    _embed_queries,
    _fanout_artifact_suppressed,
    _fanout_query_vector,
    _sdk_task_context,
    retrieve,
)
from app.sdk.types import FanoutOutcome, SearchHit
from app.sdk.utils import build_fanout_outcome
from app.services.agent.runtime.db import run_db_task
from app.shared.retrieval_artifacts import (
    RetrievalArtifactWriteError,
    begin_retrieval_artifact,
    complete_retrieval_artifact,
    fail_retrieval_artifact,
)

logger = logging.getLogger(__name__)


def _facade():
    return sys.modules.get("app.sdk.low_level.retrieval")


def _resolve_sdk_operation_context() -> tuple[uuid.UUID, int] | None:
    """Resolve the task/turn a telemetry row belongs to."""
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
        cost_usd=Decimal(str(cost_usd)) if cost_usd is not None else None,
    )
    session.add(op)
    session.commit()


def log_sdk_operation(
    operation_type: str,
    input_params: Dict[str, Any],
    result_count: Optional[int],
    duration_ms: Optional[int],
    cost_usd: Optional[float] = None,
):
    """Persist one SDK operation telemetry row (blocking, sync callers)."""
    resolved = _resolve_sdk_operation_context()
    if resolved is None:
        return
    task_id, turn_number = resolved

    facade = _facade()
    session_local = getattr(facade, "SessionLocal", SessionLocal) if facade else SessionLocal
    db = session_local()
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
    cost_usd: Optional[float] = None,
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

    facade = _facade()
    run_db_fn = getattr(facade, "run_db_task", run_db_task) if facade else run_db_task
    session_local = getattr(facade, "SessionLocal", SessionLocal) if facade else SessionLocal
    await run_db_fn(
        _task,
        operation="sdk.log_operation",
        session_factory=session_local,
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
    """Resolve the effective fanout concurrency."""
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
    """Fan-out with partial-aware status."""
    if not variants:
        raise ValueError("variants must not be empty")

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

    facade = _facade()
    embed_fn = getattr(facade, "_embed_queries", _embed_queries) if facade else _embed_queries
    retrieve_fn = getattr(facade, "retrieve", retrieve) if facade else retrieve

    vectors: list[list[float] | None] = [None] * len(variants)
    try:
        vectors = list(await embed_fn(queries))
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
                retrieval = retrieve_fn(query=query, source="index", limit=effective_limit)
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
    concurrency: int | None = None,
) -> List[SearchHit]:
    """Backward-compatible fanout returning only the deduplicated hits."""
    outcome = await fanout_detailed(
        base_query,
        variants,
        concurrency=concurrency,
    )
    return outcome.hits
