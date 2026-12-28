"""Facade for low-level retrieval SDK (search, outline, fanout, telemetry)."""
from __future__ import annotations

import os  # re-exported for test patch targets
from app.core.database import SessionLocal
from app.core.qdrant import qdrant_manager
from app.core.unit_of_work import UnitOfWork
from app.rag.embeddings.manager import EmbeddingManager
from app.services.agent.runtime.db import run_db_task
from app.services.rag.hybrid_retrieval import hybrid_search_vectors
from app.sdk.low_level.retrieval_fanout import (
    _fanout_artifact_target,
    _resolve_fanout_concurrency,
    _resolve_sdk_operation_context,
    _resolve_variant_query,
    _write_sdk_operation,
    fanout,
    fanout_detailed,
    log_sdk_operation,
    log_sdk_operation_async,
)
from app.sdk.low_level.retrieval_outline import (
    _clean_outline_title,
    _extract_outline_headings,
    _persist_outline_evidence,
    document_outline,
)
from app.sdk.low_level.retrieval_search import (
    MAX_RETRIEVAL_LIMIT,
    RetrievalProviderError,
    _build_query_filter,
    _build_search_hits,
    _embed_queries,
    _fanout_artifact_suppressed,
    _fanout_query_vector,
    _fetch_document_names,
    _retrieve_index_async,
    _sdk_task_context,
    _search_index_sync,
    list_document_summaries,
    retrieve,
    sdk_task_context,
)

__all__ = [
    "EmbeddingManager",
    "MAX_RETRIEVAL_LIMIT",
    "RetrievalProviderError",
    "SessionLocal",
    "UnitOfWork",
    "_build_query_filter",
    "_build_search_hits",
    "_clean_outline_title",
    "_embed_queries",
    "_extract_outline_headings",
    "_fanout_artifact_suppressed",
    "_fanout_artifact_target",
    "_fanout_query_vector",
    "_fetch_document_names",
    "_persist_outline_evidence",
    "_resolve_fanout_concurrency",
    "_resolve_sdk_operation_context",
    "_resolve_variant_query",
    "_retrieve_index_async",
    "_sdk_task_context",
    "_search_index_sync",
    "_write_sdk_operation",
    "document_outline",
    "fanout",
    "fanout_detailed",
    "hybrid_search_vectors",
    "list_document_summaries",
    "log_sdk_operation",
    "log_sdk_operation_async",
    "os",
    "qdrant_manager",
    "retrieve",
    "run_db_task",
    "sdk_task_context",
]
