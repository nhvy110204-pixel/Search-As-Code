# Reference — Biến cấu hình (Settings, 226 trường)

> LƯU Ý: File này được SINH TỰ ĐỘNG bởi `scripts/graph_docs_check.py --write-all`. Đừng sửa tay — sửa code nguồn rồi chạy lại lệnh trên. Kiểm tra độ tươi: `python scripts/graph_docs_check.py`.

Nguồn: `app/config/settings.py` (lớp `Settings`). Field nào nằm trong runtime-config động thì xem thêm node [01](01-bootstrap-config.md).

| Field | Kiểu | Mặc định |
|---|---|---|
| `APP_ENV` | str | 'dev' |
| `APP_DEBUG` | bool | False |
| `ADMIN_EMAILS` | list[str] | [] |
| `DB_USER` | str | — |
| `DB_PASSWORD` | str | — |
| `DB_HOST` | str | — |
| `DB_PORT` | int | — |
| `DB_NAME` | str | — |
| `FRONTEND_URL` | str | — |
| `DOMAIN_URL` | str | — |
| `ALLOWED_ORIGIN_REGEX` | str | — |
| `JWT_SECRET_KEY` | str | — |
| `JWT_REFRESH_SECRET_KEY` | str | — |
| `JWT_ALGORITHM` | str | — |
| `JWT_ACCESS_TOKEN_EXPIRE_WEEKS` | int | — |
| `JWT_REFRESH_TOKEN_EXPIRE_WEEKS` | int | — |
| `METRICS_ENABLED` | bool | True |
| `METRICS_PATH` | str | '/metrics' |
| `TRACING_ENABLED` | bool | False |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | Optional[str] | None |
| `OTEL_SERVICE_NAME` | str | 'ragflash-backend' |
| `LANGFUSE_ENABLED` | bool | False |
| `LANGFUSE_PUBLIC_KEY` | Optional[str] | None |
| `LANGFUSE_SECRET_KEY` | Optional[str] | None |
| `LANGFUSE_HOST` | str | 'http://localhost:3000' |
| `TRACE_SOURCE_SNIPPET_MAX_CHARS` | int | 1000 |
| `TRACING_BATCH_MAX_QUEUE_SIZE` | int | 2048 |
| `TRACING_BATCH_SCHEDULE_DELAY_MS` | int | 5000 |
| `TRACING_BATCH_MAX_EXPORT_BATCH_SIZE` | int | 512 |
| `TRACING_HEAVY_SANITIZE` | bool | False |
| `PROMETHEUS_MULTIPROC_DIR` | Optional[str] | None |
| `CELERY_BROKER_URL` | str | 'amqp://guest:guest@localhost:5672//' |
| `CELERY_RESULT_BACKEND` | str | 'redis://localhost:6379/0' |
| `CELERY_INGESTION_QUEUE` | str | 'ingestion' |
| `CELERY_TASK_ALWAYS_EAGER` | bool | False |
| `CELERY_TASK_EAGER_PROPAGATES` | bool | True |
| `REDIS_HOST` | str | 'localhost' |
| `REDIS_PORT` | int | 6379 |
| `REDIS_DB` | int | 0 |
| `REDIS_PASSWORD` | Optional[str] | None |
| `MAX_FILE_SIZE_BYTES` | int | 100 * 1024 * 1024 |
| `USER_QUOTA_DEFAULT_BYTES` | int | 100 * 1024 * 1024 * 1024 |
| `ALLOWED_FILE_TYPES` | list[str] | ['application/pdf', 'application/vnd.openxmlformats-officedocument.wordprocessin… |
| `ALLOWED_FILE_EXTENSIONS` | list[str] | ['.pdf', '.docx', '.txt', '.md'] |
| `PLAN_FREE_STORAGE_BYTES` | int | 1 * 1024 * 1024 * 1024 |
| `PLAN_FREE_MAX_PROJECTS` | int | 3 |
| `PLAN_FREE_MAX_DOCUMENTS_PER_PROJECT` | int | 20 |
| `PLAN_FREE_DAILY_MESSAGES` | int | 30 |
| `PLAN_FREE_DAILY_MESSAGES_BYOK` | int | 200 |
| `PLAN_FREE_MESSAGES_PER_MINUTE` | int | 5 |
| `PLAN_FREE_CONCURRENT_STREAMS` | int | 1 |
| `PLAN_FREE_DAILY_PLATFORM_TOKENS` | int | 500000 |
| `PLAN_FREE_DAILY_PLATFORM_COST_USD` | float | 0.5 |
| `PLAN_FREE_MAX_TOKENS_PER_TASK` | int | 60000 |
| `PLAN_FREE_MAX_COST_USD_PER_TASK` | float | 0.5 |
| `PLAN_ENTERPRISE_STORAGE_BYTES` | int | 500 * 1024 * 1024 * 1024 |
| `PLAN_ENTERPRISE_MAX_PROJECTS` | int | 0 |
| `PLAN_ENTERPRISE_MAX_DOCUMENTS_PER_PROJECT` | int | 0 |
| `PLAN_ENTERPRISE_DAILY_MESSAGES` | int | 5000 |
| `PLAN_ENTERPRISE_DAILY_MESSAGES_BYOK` | int | 0 |
| `PLAN_ENTERPRISE_MESSAGES_PER_MINUTE` | int | 60 |
| `PLAN_ENTERPRISE_CONCURRENT_STREAMS` | int | 5 |
| `PLAN_ENTERPRISE_DAILY_PLATFORM_TOKENS` | int | 10000000 |
| `PLAN_ENTERPRISE_DAILY_PLATFORM_COST_USD` | float | 50.0 |
| `PLAN_ENTERPRISE_MAX_TOKENS_PER_TASK` | int | 200000 |
| `PLAN_ENTERPRISE_MAX_COST_USD_PER_TASK` | float | 10.0 |
| `RATE_LIMIT_USER_UPLOADS_PER_MINUTE` | int | 10 |
| `RATE_LIMIT_PROJECT_UPLOADS_PER_MINUTE` | int | 100 |
| `CLEANUP_PIPELINE_STATE_ON_COMPLETION` | bool | False |
| `PARSE_CACHE_ROOT` | str | str(BASE_DIR / 'storage' / 'parse_cache') |
| `EMBEDDING_PROVIDER` | str | 'openai' |
| `EMBEDDING_MODEL_NAME` | str | 'text-embedding-3-small' |
| `EMBEDDING_DIMENSION` | int | 1536 |
| `OPENAI_API_KEY` | Optional[str] | None |
| `RERANKER_ENABLED` | bool | False |
| `RERANKER_MODEL_NAME` | Optional[str] | None |
| `RERANKER_CACHE_DIR` | str | str(BASE_DIR / 'storage' / 'huggingface') |
| `RERANKER_PRELOAD` | bool | False |
| `RERANKER_MAX_CANDIDATES` | int | 50 |
| `RERANKER_BATCH_SIZE` | int | 16 |
| `RERANKER_CACHE_SIZE` | int | 2 |
| `AGENT_RUNTIME_ENGINE` | str | 'native' |
| `CHAT_MODEL_NAME` | str | 'gpt-4o-mini' |
| `CHAT_MAX_INPUT_CHARS` | int | 12000 |
| `CHAT_HISTORY_LIMIT` | int | 30 |
| `CHAT_HISTORY_MAX_CHARS` | int | 50000 |
| `CHAT_STREAM_PING_SECONDS` | int | 15 |
| `CHAT_STREAM_SEND_TIMEOUT_SECONDS` | int | 15 |
| `CHAT_PROVIDER_CHUNK_TIMEOUT_SECONDS` | int | 20 |
| `LLM_COMPLETE_TIMEOUT_SECONDS` | float | 120.0 |
| `LLM_COMPLETE_ATTEMPT_TIMEOUT_SECONDS` | float | 90.0 |
| `LLM_STREAM_ATTEMPT_TIMEOUT_SECONDS` | float | 300.0 |
| `AGENT_TOOLS_ENABLED` | bool | True |
| `AGENT_TOOL_CALLING_ENABLED` | bool | False |
| `AGENT_FACET_PIPELINE_ENABLED` | bool | False |
| `AGENT_FAST_PATH_ENABLED` | bool | False |
| `CITATION_MODE_DEFAULT` | str | 'verified' |
| `AGENT_MODES_ENABLED` | list[str] | ['normal', 'plan', 'chat'] |
| `AGENT_DEFAULT_MODE` | str | 'normal' |
| `AGENT_CAPABILITY_ROUTING_ENABLED` | bool | False |
| `SANDBOX_APPROVAL_ENABLED` | bool | False |
| `AGENT_PLAN_REVIEW_TIMEOUT_SECONDS` | float | 900.0 |
| `AGENT_ASK_USER_TIMEOUT_SECONDS` | float | 600.0 |
| `AGENT_ASK_USER_ENABLED` | bool | True |
| `TOOL_MAX_PARALLEL_CALLS` | int | 8 |
| `TOOL_CALLS_PER_STEP_MAX` | int | 12 |
| `TOOL_CALL_BUDGET_PER_RUN` | int | 12 |
| `TOOL_REPAIR_MAX_TURNS` | int | 1 |
| `TOOL_STUCK_MAX_TURNS` | int | 3 |
| `TOOL_TIMEOUT_RETRIEVAL_S` | float | 45.0 |
| `TOOL_TIMEOUT_OUTLINE_S` | float | 20.0 |
| `TOOL_TIMEOUT_COMPOSE_S` | float | 30.0 |
| `TOOL_TIMEOUT_VERIFY_S` | float | 20.0 |
| `TOOL_TIMEOUT_FACET_PLAN_S` | float | 20.0 |
| `TOOL_TIMEOUT_SANDBOX_S` | float | 120.0 |
| `TOOL_OUTPUT_MAX_TOKENS` | int | 4000 |
| `AGENT_SKILLS_DIR` | str | 'skills' |
| `TAVILY_API_KEY` | str \| None | None |
| `BRAVE_API_KEY` | str \| None | None |
| `WEB_SEARCH_PROVIDER` | str | 'auto' |
| `CHAT_STREAM_TOTAL_TIMEOUT_SECONDS` | int | 600 |
| `CHAT_STREAM_DISCONNECT_GRACE_SECONDS` | float | 120.0 |
| `CHAT_STREAM_RUN_HEARTBEAT_SECONDS` | float | 5.0 |
| `CHAT_STREAM_STALE_RUN_SECONDS` | int | 30 |
| `CHAT_STREAM_RATE_LIMIT_PER_MINUTE` | int | 20 |
| `CHAT_STREAM_CONCURRENT_LIMIT` | int | 3 |
| `CHAT_STREAM_DAILY_LIMIT` | int | 500 |
| `RATE_LIMIT_REGISTRATION_PER_MINUTE` | int | 5 |
| `MEMORY_SPILL_ENABLED` | bool | True |
| `MEMORY_SPILL_THRESHOLD_TOKENS` | int | 1000 |
| `MEMORY_SPILL_MAX_BYTES_PER_RUN` | int | 10 * 1024 * 1024 |
| `MEMORY_SPILL_READ_MAX_CHARS` | int | 8000 |
| `WORKING_MEMORY_MAX_TOKENS` | int | 8000 |
| `HISTORY_SUMMARY_TRIGGER_TOKENS` | int | 12000 |
| `HISTORY_BUDGET_RATIO` | float | 0.35 |
| `HISTORY_PLAN_MAX_TOKENS` | int | 14000 |
| `HISTORY_FOLLOWUP_ENABLED` | bool | True |
| `HISTORY_FOLLOWUP_REWRITE_ENABLED` | bool | True |
| `HISTORY_FOLLOWUP_META_ENABLED` | bool | True |
| `HISTORY_FOLLOWUP_TIMEOUT_SECONDS` | float | 15.0 |
| `HISTORY_FOLLOWUP_MAX_HISTORY_CHARS` | int | 12000 |
| `HISTORY_SCOPE_GATE_ENABLED` | bool | True |
| `HISTORY_SCOPE_TIMEOUT_SECONDS` | float | 10.0 |
| `HISTORY_COMPACTION_LLM_ENABLED` | bool | True |
| `HISTORY_COMPACTION_MAX_CHARS` | int | 8000 |
| `HISTORY_COMPACTION_PROMPT_VERSION` | str | 'v1' |
| `HISTORY_COMPACTION_TIMEOUT_SECONDS` | float | 30.0 |
| `HISTORY_COMPACTION_MAX_OUTPUT_TOKENS` | int | 1800 |
| `HISTORY_COMPACTION_OVERFLOW_RECOVERY_ENABLED` | bool | True |
| `HISTORY_CHECKPOINT_TABLE_ENABLED` | bool | False |
| `SESSION_EVENT_REALTIME_ENABLED` | bool | True |
| `SESSION_EVENT_COLD_AFTER_DAYS` | int | 90 |
| `SESSION_EVENT_PAYLOAD_RETENTION_DAYS` | int | 180 |
| `SESSION_EVENT_ARCHIVE_ENABLED` | bool | True |
| `SESSION_EVENT_ARCHIVE_ROOT` | str | str(BASE_DIR / 'storage' / 'session-event-archives') |
| `HISTORY_EVENT_PROJECTOR_ENABLED` | bool | True |
| `HISTORY_EVENT_PROJECTOR_SHADOW_ENABLED` | bool | True |
| `MEMORY_L1_MAX_TOKENS` | int | 800 |
| `MEMORY_L2_MAX_TOKENS` | int | 1200 |
| `MEMORY_L3_MAX_TOKENS` | int | 1200 |
| `MEMORY_RECALL_ENABLED` | bool | True |
| `MEMORY_CONSOLIDATION_ENABLED` | bool | True |
| `MEMORY_L1_WINDOW_DAYS` | int | 7 |
| `MEMORY_EVENT_RETENTION_DAYS` | int | 90 |
| `QDRANT_URL` | str | 'http://localhost:6333' |
| `QDRANT_API_KEY` | Optional[str] | None |
| `QDRANT_COLLECTION_CHUNKS` | str | 'document_chunks' |
| `QDRANT_COLLECTION_MEMORIES` | str | 'user_memories' |
| `QDRANT_COLLECTION_SEMANTIC_CACHE` | str | 'semantic_cache' |
| `SEMANTIC_CACHE_ENABLED` | bool | True |
| `ENABLE_DIRECT_RAG_FALLBACK` | bool | True |
| `SEMANTIC_CACHE_THRESHOLD` | float | 0.92 |
| `SEMANTIC_CACHE_TTL` | int | 604800 |
| `SANDBOX_RUNTIME` | str | 'local' |
| `SANDBOX_ALLOW_LOCAL_SUBPROCESS` | bool | False |
| `SANDBOX_RUNNER_URL` | Optional[str] | None |
| `SANDBOX_RUNNER_TOKEN` | Optional[str] | None |
| `SANDBOX_RUNNER_TIMEOUT_SECONDS` | int | 120 |
| `SANDBOX_GLOBAL_CONCURRENCY_LIMIT` | int | 8 |
| `SANDBOX_USER_CONCURRENCY_LIMIT` | int | 2 |
| `SANDBOX_SLOT_TTL_SECONDS` | int | 180 |
| `INTERNAL_SDK_BASE_URL` | Optional[str] | None |
| `INTERNAL_SDK_TOKEN_SECRET` | Optional[str] | None |
| `SANDBOX_WORKSPACE_ROOT` | str | str(BASE_DIR / 'storage' / 'sandbox-workspaces') |
| `EVIDENCE_STORAGE_ROOT` | str | str(BASE_DIR / 'storage' / 'sac-evidence') |
| `ARTIFACT_STORAGE_ROOT` | str | str(BASE_DIR / 'storage' / 'task-artifacts') |
| `ALLOW_PARTIAL_EVIDENCE` | bool | True |
| `SDK_FANOUT_ENDPOINT_MAX_CONCURRENCY` | int | 4 |
| `SDK_FANOUT_MAX_CONCURRENCY` | int | 12 |
| `SDK_FANOUT_VARIANT_TIMEOUT_S` | float | 30.0 |
| `SDK_FANOUT_LIMIT_PER_VARIANT` | int | 10 |
| `SDK_FANOUT_TOP_K` | int | 24 |
| `SDK_FANOUT_REQUEST_MAX_CONCURRENCY` | int | 32 |
| `DB_TASK_TIMEOUT_SECONDS` | float | 30.0 |
| `LANGFUSE_FLUSH_TIMEOUT_SECONDS` | float | 5.0 |
| `MAX_TASK_ARTIFACT_BYTES` | int | 25 * 1024 * 1024 |
| `MAX_TASK_ARTIFACT_COUNT` | int | 20 |
| `MAX_TOKENS_PER_TASK` | int | 60000 |
| `MAX_COST_USD_PER_TASK` | float | 2.0 |
| `MAX_PLATFORM_TOKENS_PER_USER_DAILY` | int | 1000000 |
| `MAX_PLATFORM_COST_USD_PER_USER_DAILY` | float | 10.0 |
| `ESTIMATED_INPUT_COST_PER_1K_TOKENS_USD` | float | 0.001 |
| `ESTIMATED_OUTPUT_COST_PER_1K_TOKENS_USD` | float | 0.002 |
| `ESTIMATED_EMBEDDING_COST_PER_1K_TOKENS_USD` | float | 2e-05 |
| `SANDBOX_DOCKER_IMAGE` | str | 'sac-sandbox:latest' |
| `SANDBOX_DOCKER_RUNTIME` | Optional[str] | None |
| `SANDBOX_DOCKER_NETWORK` | str | 'host' |
| `SANDBOX_MEMORY` | str | '256m' |
| `SANDBOX_CPU` | float | 0.5 |
| `SANDBOX_USER` | str | 'sandbox' |
| `SANDBOX_DOCKER_TIMEOUT` | int | 60 |
| `STRICT_TELEMETRY` | bool | False |
| `PLATFORM_API_KEYS` | list[str] | [] |
| `PLATFORM_BASE_URL` | Optional[str] | None |
| `PLATFORM_FALLBACK_ROUTES` | list[dict] | [] |
| `LLM_CLIENT_POOL_MAXSIZE` | int | 64 |
| `LLM_KEY_POOL_COOLDOWN_SECONDS` | int | 60 |
| `LLM_KEY_POOL_MAX_STRIKES` | int | 2 |
| `LLM_RETRY_MAX_ATTEMPTS` | int | 3 |
| `LLM_RETRY_BASE_DELAY_SECONDS` | float | 0.5 |
| `LLM_RETRY_MAX_DELAY_SECONDS` | float | 30.0 |
| `ENCRYPTION_KEY` | Optional[str] | None |
| `RERANKER_MODEL_NAME` | Optional[str] | None |
| `RERANKER_MAX_CANDIDATES` | int | 50 |
| `RERANKER_BATCH_SIZE` | int | 16 |
| `RERANKER_CACHE_SIZE` | int | 2 |
