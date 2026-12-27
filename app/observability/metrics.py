from __future__ import annotations

import re
import time
from prometheus_client import Counter, Gauge, Histogram, Summary, make_asgi_app
from starlette.types import ASGIApp, Receive, Scope, Send

from app.config.settings import settings

AI_LATENCY_BUCKETS = (
    0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 40.0, 60.0, float("inf")
)

HTTP_REQUEST_COUNT = Counter(
    "http_requests_total",
    "Total HTTP requests handled",
    ["method", "status", "path_category"],
)

HTTP_REQUEST_LATENCY_SECONDS = Histogram(
    "http_request_latency_seconds",
    "HTTP request latency in seconds with custom AI buckets",
    ["method", "path_category"],
    buckets=AI_LATENCY_BUCKETS,
)

HTTP_EXCEPTIONS_TOTAL = Counter(
    "http_exceptions_total",
    "Total unhandled exceptions caught on the HTTP path",
    ["exception_type", "path_category"],
)

HTTP_REQUEST_SIZE_BYTES = Summary(
    "http_request_size_bytes",
    "Dung lượng request nhận vào từ client (Ingress Payload Size)",
    ["method", "path_category"],
)

HTTP_RESPONSE_SIZE_BYTES = Summary(
    "http_response_size_bytes",
    "Dung lượng response trả về cho client (Egress Payload Size)",
    ["method", "path_category"],
)

SAC_TASKS_TOTAL = Counter(
    "sac_tasks_total",
    "Total SAC tasks processed by end-status",
    ["status"],
)

SAC_SDK_CALLS_TOTAL = Counter(
    "sac_sdk_calls_total",
    "Total atomized SDK primitives executed inside sandboxes",
    ["operation"],
)

SAC_TELEMETRY_ERRORS_TOTAL = Counter(
    "sac_telemetry_errors_total",
    "Failed persistence or query operations for SaC telemetry",
    ["operation"],
)

SDK_FANOUT_ENDPOINT_CONCURRENCY_CLAMPED_TOTAL = Counter(
    "sdk_fanout_endpoint_concurrency_clamped_total",
    "Internal fanout requests whose requested concurrency exceeded the API limit",
)

# Phase 0.5: blocking database work is executed off the event loop. The
# histogram measures how long a caller waited for the worker thread and the
# counter tracks failures/timeouts so regressions are visible in production.
DB_TASK_WAIT_SECONDS = Histogram(
    "db_task_wait_seconds",
    "Wall-clock seconds a caller waited for a blocking DB task executed off the event loop",
    ["operation"],
    buckets=(
        0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5,
        1.0, 2.5, 5.0, 10.0, 30.0, float("inf"),
    ),
)

DB_TASK_ERRORS_TOTAL = Counter(
    "db_task_errors_total",
    "Blocking DB tasks that failed or timed out",
    ["operation", "error_type"],
)

CHAT_STREAMS_TOTAL = Counter(
    "chat_streams_total",
    "Total chat streams by end-status",
    ["status"],
)

# Phase 1: LLMGateway calls. Labels never carry API keys or user identifiers.
LLM_GATEWAY_CALLS_TOTAL = Counter(
    "llm_gateway_calls_total",
    "LLMGateway calls by provider, operation, and outcome status",
    ["provider", "operation", "status"],
)

LLM_GATEWAY_ERRORS_TOTAL = Counter(
    "llm_gateway_errors_total",
    "LLMGateway failures by provider and structured failure code",
    ["provider", "code"],
)

CHAT_STREAM_DURATION_SECONDS = Histogram(
    "chat_stream_duration_seconds",
    "Chat stream duration in seconds",
    ["status"],
    buckets=AI_LATENCY_BUCKETS,
)

CHAT_STREAM_TIME_TO_FIRST_DELTA_SECONDS = Histogram(
    "chat_stream_time_to_first_delta_seconds",
    "Seconds until the first chat stream delta is emitted",
    buckets=AI_LATENCY_BUCKETS,
)

CHAT_PIPELINE_STAGE_DURATION_SECONDS = Histogram(
    "chat_pipeline_stage_duration_seconds",
    "Duration of individual chat pipeline stages",
    ["stage"],
    buckets=AI_LATENCY_BUCKETS,
)

# Session-event projector shadow-compare (phase A, docs §6): the free loop
# builds the same opening history from the event log and compares it with
# the legacy chat_messages projection. Labels carry only match/mismatch —
# never session/run ids or message content.
SESSION_EVENT_PROJECTOR_SHADOW_TOTAL = Counter(
    "session_event_projector_shadow_total",
    "Session event projector shadow comparisons by result",
    ["result"],
)

SESSION_EVENT_PROJECTOR_BUILD_SECONDS = Histogram(
    "session_event_projector_build_seconds",
    "Seconds to build projected messages from session events (shadow-compare)",
    buckets=(0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, float("inf")),
)

HISTORY_COMPACTION_TOTAL = Counter(
    "history_compaction_total",
    "History compaction outcomes by implementation and result",
    ["method", "result"],
)

HISTORY_CHECKPOINT_IO_ERRORS_TOTAL = Counter(
    "history_checkpoint_io_errors_total",
    "History checkpoint persistence errors by operation",
    ["operation"],
)

OVERFLOW_RECOVERY_TOTAL = Counter(
    "overflow_recovery_total",
    "Context overflow recovery attempts by result",
    ["result"],
)

SESSION_EVENT_WRITES_TOTAL = Counter(
    "session_event_writes_total",
    "Session event writes by path and result",
    ["path", "result"],
)

SESSION_EVENT_LIFECYCLE_TOTAL = Counter(
    "session_event_lifecycle_total",
    "Session event lifecycle task outcomes",
    ["operation", "result"],
)

# Ingestion pipeline metrics
UPLOAD_REQUESTS_TOTAL = Counter(
    'upload_requests_total',
    'Total upload requests',
    ['status']  # success, failed, quota_exceeded, rate_limited
)

UPLOAD_FILE_SIZE_BYTES = Histogram(
    'upload_file_size_bytes',
    'File size distribution for uploads',
    buckets=[1e6, 10e6, 50e6, 100e6]  # 1MB, 10MB, 50MB, 100MB
)

QUOTA_EXCEEDED_TOTAL = Counter(
    'quota_exceeded_total',
    'Total quota exceeded errors',
    ['user_id', 'project_id']
)

RATE_LIMIT_EXCEEDED_TOTAL = Counter(
    'rate_limit_exceeded_total',
    'Total rate limit exceeded errors',
    ['key_type']  # user, project
)

INGESTION_TASKS_TOTAL = Counter(
    'ingestion_tasks_total',
    'Total ingestion tasks',
    ['status']  # pending, processing, completed, failed
)

INGESTION_STEP_DURATION_SECONDS = Histogram(
    'ingestion_step_duration_seconds',
    'Duration of ingestion pipeline steps',
    ['step'],  # parse, summary, chunk, dedup, enrich, embed, link, finalize
    buckets=[0.1, 0.5, 1, 5, 10, 30, 60, 300]
)

INGESTION_STEP_RETRIES_TOTAL = Counter(
    'ingestion_step_retries_total',
    'Total retries for ingestion steps',
    ['step']
)

INGESTION_FAILED_CHUNKS_TOTAL = Counter(
    'ingestion_failed_chunks_total',
    'Total failed chunks during embedding',
    ['document_id']
)

INGESTION_EMBEDDING_BATCH_SIZE = Histogram(
    'ingestion_embedding_batch_size',
    'Batch size for embedding operations',
    buckets=[1, 5, 10, 20, 50, 100]
)

INGESTION_COST_USD_TOTAL = Counter(
    'ingestion_cost_usd_total',
    'Total cost in USD for ingestion operations',
    ['operation']  # embedding, summarization
)

INGESTION_DOCUMENT_SIZE_BYTES = Histogram(
    'ingestion_document_size_bytes',
    'Document size distribution for ingestion',
    buckets=[1e4, 1e5, 1e6, 10e6, 100e6]  # 10KB, 100KB, 1MB, 10MB, 100MB
)

INGESTION_QDRANT_UPSERTS_TOTAL = Counter(
    'ingestion_qdrant_upserts_total',
    'Total Qdrant upsert operations',
    ['status']  # success, failed
)

INGESTION_ACTIVE_TASKS = Gauge(
    'ingestion_active_tasks',
    'Number of currently active ingestion tasks'
)

INGESTION_CHUNK_DEDUP_RATIO = Gauge(
    'ingestion_chunk_dedup_ratio',
    'Ratio of deduplicated chunks (existing / total)',
    ['document_id']
)

INGESTION_RECONCILIATION_INVARIANTS_TOTAL = Counter(
    'ingestion_reconciliation_invariants_total',
    'Total documents evaluated by Reconciliation Gate by outcome',
    ['outcome']  # matched, partially_available, violated_links, violated_failed_ratio
)

INGESTION_QUALITY_SCORE_DISTRIBUTION = Histogram(
    'ingestion_quality_score_distribution',
    'Distribution of document quality scores evaluated by Quality Gate',
    ['profile'],
    buckets=[0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
)

INGESTION_CHUNKS_PER_DOCUMENT = Histogram(
    'ingestion_chunks_per_document',
    'Distribution of chunk count per ingested document',
    buckets=[5, 20, 50, 100, 250, 500, 1000, 5000]
)

# Memory upgrade (M0-M3): spill / compaction / consolidation / qdrant sync.
MEMORY_SPILL_TOTAL = Counter(
    "memory_spill_total",
    "Sandbox outputs offloaded to the spill store",
    ["source"],
)

MEMORY_SPILL_TOKENS_SAVED = Counter(
    "memory_spill_tokens_saved_total",
    "Tokens kept out of observations by spilling",
)

MEMORY_COMPACTION_TOKENS_SAVED = Counter(
    "memory_compaction_tokens_saved_total",
    "Tokens saved by deterministic history compaction in the chat preparer",
)

MEMORY_OPS_TOTAL = Counter(
    "memory_consolidator_ops_total",
    "Consolidator operations by op and outcome",
    ["op", "status"],
)

MEMORY_DEDUP_HITS_TOTAL = Counter(
    "memory_dedup_hits_total",
    "Memory writes skipped as duplicates (hash or cosine)",
    ["kind"],
)

MEMORY_RECALL_FALLBACK_TOTAL = Counter(
    "memory_recall_fallback_total",
    "Memory recalls that fell back to the Postgres query",
)

MEMORY_QDRANT_SYNC_FAILURES_TOTAL = Counter(
    "memory_qdrant_sync_failures_total",
    "Qdrant sync failures after the Postgres commit (eventual-consistency resync enqueued)",
    ["op"],
)

CITATION_FILTERED_TOTAL = Counter(
    "citation_filtered_total",
    "Answers retained/refused after citation filtering removed unverified content",
    ["outcome"],  # filtered_partial, refusal
)

# Audit log metrics
AUDIT_LOG_EVENTS_TOTAL = Counter(
    'audit_log_events_total',
    'Total audit log events recorded',
    ['action', 'status']
)

AUDIT_LOG_FAILED_TOTAL = Counter(
    'audit_log_failed_total',
    'Total failed audit log events',
    ['action']
)

class ASGIMetricsMiddleware:
    """Pure ASGI Middleware: Đảm bảo luồng Stream Token,

    không bị cache toàn bộ dữ liệu vào RAM gây tăng Latency/OOM.
    """
    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        if path == settings.METRICS_PATH:
            await self.app(scope, receive, send)
            return

        start_time = time.perf_counter()
        method = scope.get("method", "UNKNOWN")
        status_code = "500"
        response_size = 0

        headers = dict(scope.get("headers", []))
        request_size = int(headers.get(b"content-length", b"0").decode("utf-8", errors="ignore"))

        async def send_wrapper(message):
            nonlocal status_code, response_size
            if message["type"] == "http.response.start":
                status_code = str(message["status"])
            elif message["type"] == "http.response.body":
                body = message.get("body", b"")
                response_size += len(body)
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        except Exception as e:
            route = scope.get("route")
            path_cat = route.path if route and hasattr(route, "path") else path
            HTTP_EXCEPTIONS_TOTAL.labels(exception_type=e.__class__.__name__, path_category=path_cat).inc()
            raise
        finally:
            latency = time.perf_counter() - start_time
            
            route = scope.get("route")
            path_cat = route.path if route and hasattr(route, "path") else path

            HTTP_REQUEST_COUNT.labels(method=method, status=status_code, path_category=path_cat).inc()
            HTTP_REQUEST_LATENCY_SECONDS.labels(method=method, path_category=path_cat).observe(latency)
            HTTP_REQUEST_SIZE_BYTES.labels(method=method, path_category=path_cat).observe(request_size)
            HTTP_RESPONSE_SIZE_BYTES.labels(method=method, path_category=path_cat).observe(response_size)


def init_metrics(app: ASGIApp):
    """Gắn ASGI app của Prometheus và kích hoạt lớp bọc Middleware điều phối."""
    if not settings.METRICS_ENABLED:
        return

    metrics_app = make_asgi_app()
    mount_path = settings.METRICS_PATH or "/metrics"
    app.mount(mount_path, metrics_app)
    app.add_middleware(ASGIMetricsMiddleware)


def _sanitize_coarse_path(path: str) -> str:

    if not path or path == "/":
        return "root"

    path = re.sub(r"[0-9a-fA-F]{8,}", ":id", path)
    path = re.sub(r"\b\d+\b", ":id", path)

    parts = [p for p in path.split("/") if p]
    return parts[0] if parts else "root"


def record_sac_task_status(status: str):
    SAC_TASKS_TOTAL.labels(status=status).inc()


def record_sac_sdk_call(operation: str):
    SAC_SDK_CALLS_TOTAL.labels(operation=operation).inc()


def record_chat_stream_started():
    CHAT_STREAMS_TOTAL.labels(status="started").inc()


def record_chat_stream_completed(duration_seconds: float, time_to_first_delta_seconds: float | None):
    CHAT_STREAMS_TOTAL.labels(status="completed").inc()
    CHAT_STREAM_DURATION_SECONDS.labels(status="completed").observe(duration_seconds)
    if time_to_first_delta_seconds is not None:
        CHAT_STREAM_TIME_TO_FIRST_DELTA_SECONDS.observe(time_to_first_delta_seconds)


def record_chat_stream_failed(duration_seconds: float):
    CHAT_STREAMS_TOTAL.labels(status="failed").inc()
    CHAT_STREAM_DURATION_SECONDS.labels(status="failed").observe(duration_seconds)


def record_chat_stream_disconnected(duration_seconds: float):
    CHAT_STREAMS_TOTAL.labels(status="disconnected").inc()
    CHAT_STREAM_DURATION_SECONDS.labels(status="disconnected").observe(duration_seconds)


def record_chat_pipeline_stage(stage: str, duration_seconds: float) -> None:
    CHAT_PIPELINE_STAGE_DURATION_SECONDS.labels(stage=stage).observe(
        max(duration_seconds, 0.0)
    )


def record_session_event_projector_shadow(result: str, build_seconds: float | None = None) -> None:
    """Record one shadow-compare outcome ("match"|"mismatch") + build time."""
    if result not in ("match", "mismatch"):
        result = "mismatch"
    SESSION_EVENT_PROJECTOR_SHADOW_TOTAL.labels(result=result).inc()
    if build_seconds is not None:
        SESSION_EVENT_PROJECTOR_BUILD_SECONDS.observe(max(float(build_seconds), 0.0))


# Ingestion metric helper functions
def track_upload_status(status: str):
    """Track upload request status."""
    UPLOAD_REQUESTS_TOTAL.labels(status=status).inc()


def track_file_size(file_size: int):
    """Track uploaded file size."""
    UPLOAD_FILE_SIZE_BYTES.observe(file_size)


def track_quota_exceeded(user_id: str, project_id: str):
    """Track quota exceeded event."""
    QUOTA_EXCEEDED_TOTAL.labels(user_id=user_id, project_id=project_id).inc()


def track_rate_limit_exceeded(key_type: str):
    """Track rate limit exceeded event."""
    RATE_LIMIT_EXCEEDED_TOTAL.labels(key_type=key_type).inc()


def track_ingestion_task_status(status: str):
    """Track ingestion task status change."""
    INGESTION_TASKS_TOTAL.labels(status=status).inc()


def track_step_duration(step_name: str):
    """Decorator to track step duration in Prometheus."""
    def decorator(func):
        async def wrapper(*args, **kwargs):
            import time
            start_time = time.time()
            try:
                result = await func(*args, **kwargs)
                duration = time.time() - start_time
                INGESTION_STEP_DURATION_SECONDS.labels(step=step_name).observe(duration)
                return result
            except Exception as e:
                duration = time.time() - start_time
                INGESTION_STEP_DURATION_SECONDS.labels(step=step_name).observe(duration)
                INGESTION_STEP_RETRIES_TOTAL.labels(step=step_name).inc()
                raise
        return wrapper
    return decorator


def track_failed_chunks(document_id: str, count: int):
    """Track failed chunks for a document."""
    INGESTION_FAILED_CHUNKS_TOTAL.labels(document_id=document_id).inc(count)


def track_embedding_batch_size(batch_size: int):
    """Track embedding batch size."""
    INGESTION_EMBEDDING_BATCH_SIZE.observe(batch_size)


def track_cost(operation: str, cost_usd: float):
    """Track operation cost in USD."""
    INGESTION_COST_USD_TOTAL.labels(operation=operation).inc(cost_usd)


def track_document_size(document_size: int):
    """Track document size for ingestion."""
    INGESTION_DOCUMENT_SIZE_BYTES.observe(document_size)


def track_qdrant_upsert(status: str):
    """Track Qdrant upsert operation."""
    INGESTION_QDRANT_UPSERTS_TOTAL.labels(status=status).inc()


def set_active_tasks(count: int):
    """Set the number of active ingestion tasks."""
    INGESTION_ACTIVE_TASKS.set(count)


def set_chunk_dedup_ratio(document_id: str, ratio: float):
    """Set the chunk deduplication ratio for a document."""
    INGESTION_CHUNK_DEDUP_RATIO.labels(document_id=document_id).set(ratio)


def track_reconciliation_outcome(outcome: str):
    """Track outcome of Reconciliation Gate (matched, partially_available, violated_links, violated_failed_ratio)."""
    INGESTION_RECONCILIATION_INVARIANTS_TOTAL.labels(outcome=outcome).inc()


def track_quality_score(profile: str, score: float):
    """Track Quality Gate score distribution per document profile."""
    INGESTION_QUALITY_SCORE_DISTRIBUTION.labels(profile=profile).observe(score)


def track_chunks_count(chunk_count: int):
    """Track chunk count distribution for an ingested document."""
    INGESTION_CHUNKS_PER_DOCUMENT.observe(chunk_count)


# Audit log metric helper functions
def record_audit_log_event(action: str, status: str):
    """Record audit log event in Prometheus."""
    AUDIT_LOG_EVENTS_TOTAL.labels(action=action, status=status).inc()


def record_audit_log_failed(action: str):
    """Record failed audit log event in Prometheus."""
    AUDIT_LOG_FAILED_TOTAL.labels(action=action).inc()


def record_citation_filtered(outcome: str):
    """Record an answer retained (or refused) after citation filtering."""
    CITATION_FILTERED_TOTAL.labels(outcome=outcome).inc()
