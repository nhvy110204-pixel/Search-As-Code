from functools import lru_cache
import logging
import os
from pathlib import Path
from typing import Literal, Optional

logger = logging.getLogger(__name__)

from cryptography.fernet import Fernet
from pydantic import ConfigDict, field_validator, model_validator
from pydantic_settings import BaseSettings
from sqlalchemy.engine import URL

BASE_DIR = Path(__file__).resolve().parents[2]
APP_ENV = os.getenv("APP_ENV", "dev").lower()


class Settings(BaseSettings):
    APP_ENV: str = "dev"
    APP_DEBUG: bool = False
    ADMIN_EMAILS: list[str] = []

    # Database
    DB_USER: str
    DB_PASSWORD: str
    DB_HOST: str
    DB_PORT: int
    DB_NAME: str

    # Security & CORS
    FRONTEND_URL: str
    DOMAIN_URL: str
    ALLOWED_ORIGIN_REGEX: str

    # JWT Authentication
    JWT_SECRET_KEY: str
    JWT_REFRESH_SECRET_KEY: str
    JWT_ALGORITHM: str
    JWT_ACCESS_TOKEN_EXPIRE_WEEKS: int
    JWT_REFRESH_TOKEN_EXPIRE_WEEKS: int

    # --- OBSERVABILITY 
    METRICS_ENABLED: bool = True
    METRICS_PATH: str = "/metrics"

    TRACING_ENABLED: bool = False
    OTEL_EXPORTER_OTLP_ENDPOINT: Optional[str] = None
    OTEL_SERVICE_NAME: str = "ragflash-backend"
    LANGFUSE_ENABLED: bool = False
    LANGFUSE_PUBLIC_KEY: Optional[str] = None
    LANGFUSE_SECRET_KEY: Optional[str] = None
    LANGFUSE_HOST: str = "http://localhost:3000"
    TRACE_SOURCE_SNIPPET_MAX_CHARS: int = 1000

    TRACING_BATCH_MAX_QUEUE_SIZE: int = 2048
    TRACING_BATCH_SCHEDULE_DELAY_MS: int = 5000
    TRACING_BATCH_MAX_EXPORT_BATCH_SIZE: int = 512

    TRACING_HEAVY_SANITIZE: bool = False

    # Prometheus multiprocess mode 
    PROMETHEUS_MULTIPROC_DIR: Optional[str] = None

    # Celery configuration
    CELERY_BROKER_URL: str = "amqp://guest:guest@localhost:5672//"
    CELERY_RESULT_BACKEND: str = "redis://localhost:6379/0"
    CELERY_INGESTION_QUEUE: str = "ingestion"
    CELERY_TASK_ALWAYS_EAGER: bool = False
    CELERY_TASK_EAGER_PROPAGATES: bool = True

    # Redis configuration
    REDIS_HOST: str = "localhost"
    REDIS_PORT: int = 6379
    REDIS_DB: int = 0
    REDIS_PASSWORD: Optional[str] = None

    # File upload configuration
    MAX_FILE_SIZE_BYTES: int = 100 * 1024 * 1024  # 100MB
    USER_QUOTA_DEFAULT_BYTES: int = 100 * 1024 * 1024 * 1024  # 100GB
    ALLOWED_FILE_TYPES: list[str] = [
        "application/pdf",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "text/plain",
        "text/markdown"
    ]
    ALLOWED_FILE_EXTENSIONS: list[str] = [".pdf", ".docx", ".txt", ".md"]

    # --- Gói tài khoản & hạn mức sử dụng miễn phí ---
    # Gói Pro dùng các giá trị mặc định ở nhóm Chat/Budget bên dưới nên không cần khai báo riêng.
    # Số liệu thực tế (103 task `sac_tasks`): trung bình ~2.000 token/câu hỏi, cao nhất ~5.200,
    # chi phí trung bình ~$0.002/câu hỏi. 30 câu/ngày ≈ 60K token ≈ $0.06 nên hạn mức token
    # và chi phí ngày đặt rộng hơn nhiều so với hạn mức số tin nhắn, vốn là chốt chặn thật.
    PLAN_FREE_STORAGE_BYTES: int = 1 * 1024 * 1024 * 1024  # 1GB
    PLAN_FREE_MAX_PROJECTS: int = 3
    PLAN_FREE_MAX_DOCUMENTS_PER_PROJECT: int = 20
    PLAN_FREE_DAILY_MESSAGES: int = 30
    PLAN_FREE_DAILY_MESSAGES_BYOK: int = 200
    PLAN_FREE_MESSAGES_PER_MINUTE: int = 5
    PLAN_FREE_CONCURRENT_STREAMS: int = 1
    PLAN_FREE_DAILY_PLATFORM_TOKENS: int = 500_000
    PLAN_FREE_DAILY_PLATFORM_COST_USD: float = 0.5
    PLAN_FREE_MAX_TOKENS_PER_TASK: int = 60_000
    PLAN_FREE_MAX_COST_USD_PER_TASK: float = 0.5

    PLAN_ENTERPRISE_STORAGE_BYTES: int = 500 * 1024 * 1024 * 1024  # 500GB
    PLAN_ENTERPRISE_MAX_PROJECTS: int = 0  # 0 = không giới hạn
    PLAN_ENTERPRISE_MAX_DOCUMENTS_PER_PROJECT: int = 0  # 0 = không giới hạn
    PLAN_ENTERPRISE_DAILY_MESSAGES: int = 5_000
    PLAN_ENTERPRISE_DAILY_MESSAGES_BYOK: int = 0  # 0 = không giới hạn
    PLAN_ENTERPRISE_MESSAGES_PER_MINUTE: int = 60
    PLAN_ENTERPRISE_CONCURRENT_STREAMS: int = 5
    PLAN_ENTERPRISE_DAILY_PLATFORM_TOKENS: int = 10_000_000
    PLAN_ENTERPRISE_DAILY_PLATFORM_COST_USD: float = 50.0
    PLAN_ENTERPRISE_MAX_TOKENS_PER_TASK: int = 200_000
    PLAN_ENTERPRISE_MAX_COST_USD_PER_TASK: float = 10.0

    # Rate limiting
    RATE_LIMIT_USER_UPLOADS_PER_MINUTE: int = 10
    RATE_LIMIT_PROJECT_UPLOADS_PER_MINUTE: int = 100

    # Pipeline configuration
    CLEANUP_PIPELINE_STATE_ON_COMPLETION: bool = False  # Keep for debugging by default
    PARSE_CACHE_ROOT: str = str(BASE_DIR / "storage" / "parse_cache")

    # Embedding provider configuration
    EMBEDDING_PROVIDER: str = "openai"
    EMBEDDING_MODEL_NAME: str = "text-embedding-3-small"
    EMBEDDING_DIMENSION: int = 1536
    OPENAI_API_KEY: Optional[str] = None

    # Cross-encoder reranker
    RERANKER_ENABLED: bool = False
    RERANKER_MODEL_NAME: Optional[str] = None
    RERANKER_CACHE_DIR: str = str(BASE_DIR / "storage" / "huggingface")
    RERANKER_PRELOAD: bool = False
    RERANKER_MAX_CANDIDATES: int = 50
    RERANKER_BATCH_SIZE: int = 16
    RERANKER_CACHE_SIZE: int = 2

    # Chat streaming
    # Phase 4: the native AgentLoopRunner + StreamBus path is the only
    # engine. The setting is retained (default "native") so existing
    # deployments keep validating; any other value is ignored.
    AGENT_RUNTIME_ENGINE: str = "native"
    CHAT_MODEL_NAME: str = "gpt-4o-mini"
    CHAT_MAX_INPUT_CHARS: int = 12000
    CHAT_HISTORY_LIMIT: int = 30
    CHAT_HISTORY_MAX_CHARS: int = 50000
    CHAT_STREAM_PING_SECONDS: int = 15
    CHAT_STREAM_SEND_TIMEOUT_SECONDS: int = 15
    CHAT_PROVIDER_CHUNK_TIMEOUT_SECONDS: int = 20
    # Overall budget for one gateway.complete() call, route attempts and
    # backoff included; the per-attempt bound keeps one stalled provider
    # call from consuming the whole budget. The per-attempt total bound for
    # gateway streams (the per-chunk idle watchdog above still applies
    # within an attempt) protects against slow-dripping responses.
    LLM_COMPLETE_TIMEOUT_SECONDS: float = 120.0
    LLM_COMPLETE_ATTEMPT_TIMEOUT_SECONDS: float = 90.0
    LLM_STREAM_ATTEMPT_TIMEOUT_SECONDS: float = 300.0
    # --- Agent tools (AGENT_TOOLS_PROD_PLAN T0-T4) ---
    # AGENT_TOOLS_ENABLED=True selects the registry-backed ToolHost; False
    # restores the plain NodeHost unchanged (the documented rollback path).
    AGENT_TOOLS_ENABLED: bool = True
    AGENT_TOOL_CALLING_ENABLED: bool = False
    AGENT_FACET_PIPELINE_ENABLED: bool = False
    # Lát E fast-path: skip the reasoner loop entirely when the facet
    # pipeline is on and the planner already seeded facets into state.
    AGENT_FAST_PATH_ENABLED: bool = False
    # Default citation mode when the client sends none. Verified mode keeps
    # the LLM citation-verify/retry loop on; "off" is an explicit opt-out.
    CITATION_MODE_DEFAULT: str = "verified"
    # "sac" is deliberately absent: hidden from the UI by default, opt back
    # in by adding it here for deployments that run the sandbox runner.
    AGENT_MODES_ENABLED: list[str] = ["normal", "plan", "chat"]
    AGENT_DEFAULT_MODE: str = "normal"
    # Capability routing selects per-run tool/mode capabilities; off by default.
    AGENT_CAPABILITY_ROUTING_ENABLED: bool = False
    # Require approval before sandbox code execution; off by default.
    SANDBOX_APPROVAL_ENABLED: bool = False
    # Lát J: how long a turn waits for the user before it gives up on the
    # pending interaction. Plan review = the plan must be approved before
    # execution continues; ask_user = the model asked a question mid-run.
    AGENT_PLAN_REVIEW_TIMEOUT_SECONDS: float = 900.0
    AGENT_ASK_USER_TIMEOUT_SECONDS: float = 600.0
    # Lát J: model-callable ask.user. Off removes the tool from the
    # model-visible surface, so a run cannot pause for a question.
    AGENT_ASK_USER_ENABLED: bool = True
    TOOL_MAX_PARALLEL_CALLS: int = 8
    TOOL_CALLS_PER_STEP_MAX: int = 12
    TOOL_CALL_BUDGET_PER_RUN: int = 12
    # Max turns spent repairing a recoverably failing tool call.
    TOOL_REPAIR_MAX_TURNS: int = 1
    # Max turns before a run repeating the same tool/result is stuck.
    TOOL_STUCK_MAX_TURNS: int = 3
    TOOL_TIMEOUT_RETRIEVAL_S: float = 45.0
    TOOL_TIMEOUT_OUTLINE_S: float = 20.0
    TOOL_TIMEOUT_COMPOSE_S: float = 30.0
    TOOL_TIMEOUT_VERIFY_S: float = 20.0
    TOOL_TIMEOUT_FACET_PLAN_S: float = 20.0
    TOOL_TIMEOUT_SANDBOX_S: float = 120.0
    TOOL_OUTPUT_MAX_TOKENS: int = 4000
    # Skill library root for the skill.read/skill.list tools: one directory
    # per skill containing SKILL.md (<AGENT_SKILLS_DIR>/<name>/SKILL.md).
    AGENT_SKILLS_DIR: str = "skills"
    # Optional Tavily key enabling web.search; empty = web tools stay
    # unmounted (readiness gate at mount time, handler also fail-safes).
    TAVILY_API_KEY: str | None = None
    # Optional Brave Search key (fallback provider when Tavily is absent).
    BRAVE_API_KEY: str | None = None
    # Web search provider preference: "auto" tries Tavily then Brave;
    # a named value restricts selection to that provider only.
    WEB_SEARCH_PROVIDER: str = "auto"

    # Phase 2: enforced by CancellationController as the total stream deadline.
    # 600s (was 120s, previously only a Redis active-set expiry): a legitimate
    # multi-turn SaC run (LLM + sandbox per turn) routinely exceeds 120s.
    CHAT_STREAM_TOTAL_TIMEOUT_SECONDS: int = 600
    # Grace window after an SSE client detaches mid-run: the native runner
    # keeps going and may be resumed on reconnect within this window;
    # afterwards the detached finisher cancels and settles the run.
    CHAT_STREAM_DISCONNECT_GRACE_SECONDS: float = 120.0
    # Producer heartbeat: the pump touches the run row's updated_at at
    # this interval (lease), independent of event flow.
    CHAT_STREAM_RUN_HEARTBEAT_SECONDS: float = 5.0
    # A STARTED/STREAMING run whose heartbeat is older than this is an
    # orphan (worker lost / process restart): resume reclaims it as
    # FAILED (worker_lost) instead of answering 409, and the startup
    # sweep settles any leftovers. Must stay well above the heartbeat
    # interval so a live (even if temporarily silent) run is never reaped.
    CHAT_STREAM_STALE_RUN_SECONDS: int = 30
    CHAT_STREAM_RATE_LIMIT_PER_MINUTE: int = 20
    CHAT_STREAM_CONCURRENT_LIMIT: int = 3
    CHAT_STREAM_DAILY_LIMIT: int = 500
    RATE_LIMIT_REGISTRATION_PER_MINUTE: int = 5

    # --- Memory upgrade (M0-M3) ---
    # Working memory: spill large sandbox output to state_dir/spill/ and let
    # the model re-read slices via sdk.read_spill(). Disabling restores the
    # legacy fixed-char truncation in the executor observation.
    MEMORY_SPILL_ENABLED: bool = True
    MEMORY_SPILL_THRESHOLD_TOKENS: int = 1000
    MEMORY_SPILL_MAX_BYTES_PER_RUN: int = 10 * 1024 * 1024  # 10MB per run
    MEMORY_SPILL_READ_MAX_CHARS: int = 8000
    # Hard token ceiling for build_working_memory() output (whole emit).
    WORKING_MEMORY_MAX_TOKENS: int = 8000
    # Legacy ceiling for the compaction trigger: effective trigger is
    # min(derived window budget, this) — never later than the historic
    # fixed threshold, earlier only for small-window models.
    HISTORY_SUMMARY_TRIGGER_TOKENS: int = 12000
    # Window-relative history budget (DeepTutor-style): derived trigger =
    # min(max(256, effective_window * HISTORY_BUDGET_RATIO),
    #     HISTORY_PLAN_MAX_TOKENS, HISTORY_SUMMARY_TRIGGER_TOKENS).
    HISTORY_BUDGET_RATIO: float = 0.35
    HISTORY_PLAN_MAX_TOKENS: int = 14000
    # --- Follow-up / meta-question handling (hybrid history assembly) ---
    # The routed model itself classifies every history-bearing turn
    # (meta/rewrite/direct); the first turn of a session never pays for it.
    HISTORY_FOLLOWUP_ENABLED: bool = True
    HISTORY_FOLLOWUP_REWRITE_ENABLED: bool = True
    HISTORY_FOLLOWUP_META_ENABLED: bool = True
    HISTORY_FOLLOWUP_TIMEOUT_SECONDS: float = 15.0
    HISTORY_FOLLOWUP_MAX_HISTORY_CHARS: int = 12000
    # Scope gate for mode Thường (chat): blocks turns outside the project's
    # document/topic scope before the free loop; see services/chat/scope_gate.py.
    HISTORY_SCOPE_GATE_ENABLED: bool = True
    HISTORY_SCOPE_TIMEOUT_SECONDS: float = 10.0
    # LLM structured compaction checkpoint above the trigger token count
    # (persisted on the session row's metadata_, extractive fallback).
    HISTORY_COMPACTION_LLM_ENABLED: bool = True
    HISTORY_COMPACTION_MAX_CHARS: int = 8000
    HISTORY_COMPACTION_PROMPT_VERSION: str = "v1"
    HISTORY_COMPACTION_TIMEOUT_SECONDS: float = 30.0
    HISTORY_COMPACTION_MAX_OUTPUT_TOKENS: int = 1800
    # Overflow recovery: when the provider rejects a turn for exceeding the
    # model context window (real window smaller than our token estimate),
    # force-compact history once and retry the turn's main model call.
    # Only ever triggers on a genuine overflow error; off restores legacy.
    HISTORY_COMPACTION_OVERFLOW_RECOVERY_ENABLED: bool = True
    # Pha 2 (compaction-checkpoint prod plan): off = legacy metadata_ store;
    # on = chat_history_checkpoints table with legacy dual-read/migrate-on-read.
    HISTORY_CHECKPOINT_TABLE_ENABLED: bool = False
    SESSION_EVENT_REALTIME_ENABLED: bool = True
    # --- Session event log lifecycle (cold archive + retention) ---
    # Sessions idle longer than COLD_AFTER_DAYS are exported to a checksummed
    # gzip JSONL archive (see app/services/chat/session_event_lifecycle.py);
    # heavy loop.*/tool.* payloads older than PAYLOAD_RETENTION_DAYS are
    # stripped, and rows of soft-deleted sessions past that threshold are
    # deleted outright. ARCHIVE_ENABLED=False is the rollback switch for the
    # archive beat task (backfill/purge keep their own schedules).
    SESSION_EVENT_COLD_AFTER_DAYS: int = 90
    SESSION_EVENT_PAYLOAD_RETENTION_DAYS: int = 180
    SESSION_EVENT_ARCHIVE_ENABLED: bool = True
    SESSION_EVENT_ARCHIVE_ROOT: str = str(BASE_DIR / "storage" / "session-event-archives")
    # Phase B cutover switch (mode Thường/chat only): on by default —
    # the free loop builds its opening messages from session_events,
    # falling back to the legacy chat_messages projection whenever the
    # log is empty/unusable or the branch cannot be determined.
    # Kill-switch: set False (env/runtime config) to return to the
    # legacy projection immediately, no redeploy. Grounded modes never
    # read this flag. See docs/normal-free-loop-pattern.md §6.
    HISTORY_EVENT_PROJECTOR_ENABLED: bool = True
    # Phase A shadow-compare: on by default because it never changes the
    # messages sent to the model — it only builds/project-compares the
    # event-log projection, records Prometheus metrics and logs mismatches.
    HISTORY_EVENT_PROJECTOR_SHADOW_ENABLED: bool = True
    # Per-layer recall budgets (PlanPhase injection).
    MEMORY_L1_MAX_TOKENS: int = 800
    MEMORY_L2_MAX_TOKENS: int = 1200
    MEMORY_L3_MAX_TOKENS: int = 1200
    MEMORY_RECALL_ENABLED: bool = True
    MEMORY_CONSOLIDATION_ENABLED: bool = True
    # L1 stamps window / retention.
    MEMORY_L1_WINDOW_DAYS: int = 7
    MEMORY_EVENT_RETENTION_DAYS: int = 90

    # Qdrant Vector DB
    QDRANT_URL: str = "http://localhost:6333"
    QDRANT_API_KEY: Optional[str] = None
    QDRANT_COLLECTION_CHUNKS: str = "document_chunks"
    QDRANT_COLLECTION_MEMORIES: str = "user_memories"
    
    # Cấu hình Semantic Cache (Qdrant + Redis)
    QDRANT_COLLECTION_SEMANTIC_CACHE: str = "semantic_cache"
    SEMANTIC_CACHE_ENABLED: bool = True
    ENABLE_DIRECT_RAG_FALLBACK: bool = True
    SEMANTIC_CACHE_THRESHOLD: float = 0.92
    SEMANTIC_CACHE_TTL: int = 604800  # Thời gian lưu cache (7 ngày)

    # Sandbox configurations
    # Production always executes generated Python through the isolated runner sidecar.
    SANDBOX_RUNTIME: str = "local"           # "local", "docker" (legacy dev), or "runner"
    SANDBOX_ALLOW_LOCAL_SUBPROCESS: bool = False
    SANDBOX_RUNNER_URL: Optional[str] = None
    SANDBOX_RUNNER_TOKEN: Optional[str] = None
    SANDBOX_RUNNER_TIMEOUT_SECONDS: int = 120
    SANDBOX_GLOBAL_CONCURRENCY_LIMIT: int = 8
    SANDBOX_USER_CONCURRENCY_LIMIT: int = 2
    SANDBOX_SLOT_TTL_SECONDS: int = 180
    INTERNAL_SDK_BASE_URL: Optional[str] = None
    INTERNAL_SDK_TOKEN_SECRET: Optional[str] = None
    SANDBOX_WORKSPACE_ROOT: str = str(BASE_DIR / "storage" / "sandbox-workspaces")
    EVIDENCE_STORAGE_ROOT: str = str(BASE_DIR / "storage" / "sac-evidence")
    ARTIFACT_STORAGE_ROOT: str = str(BASE_DIR / "storage" / "task-artifacts")
    # Graph-level policy: partial fanout evidence is usable only when the run is
    # explicitly allowed to continue on degraded retrieval coverage.
    ALLOW_PARTIAL_EVIDENCE: bool = True
    # The API process owns backend retrieval; keep the fanout endpoint bounded
    # independently of the sandbox SDK's own default concurrency.
    SDK_FANOUT_ENDPOINT_MAX_CONCURRENCY: int = 4
    # Phase 0.5 - bounds for the *internal* SDK fanout (app/sdk/low_level/
    # retrieval.py). These are NOT the same knob as
    # SDK_FANOUT_ENDPOINT_MAX_CONCURRENCY above: that one clamps the public
    # /internal/sdk/fanout endpoint before the request reaches the SDK, while
    # the four settings below bound the fanout implementation itself (default
    # and maximum concurrency, per-variant timeout, per-variant result limit
    # and the final top-k applied after deduplication).
    SDK_FANOUT_MAX_CONCURRENCY: int = 12
    SDK_FANOUT_VARIANT_TIMEOUT_S: float = 30.0
    SDK_FANOUT_LIMIT_PER_VARIANT: int = 10
    # The finalizer accepts up to 24 evidence items (_MAX_FINALIZER_EVIDENCE),
    # so the fanout must not cap the deduplicated hits below that limit.
    SDK_FANOUT_TOP_K: int = 24
    # The /internal/sdk/fanout request model accepts a concurrency up to this
    # value. It is only a request validation bound - the endpoint itself
    # clamps the value to SDK_FANOUT_ENDPOINT_MAX_CONCURRENCY above.
    SDK_FANOUT_REQUEST_MAX_CONCURRENCY: int = 32
    # Phase 0.5 - wall-clock budget for blocking helpers that are executed off
    # the event loop (see app/services/agent/runtime/db.py).
    DB_TASK_TIMEOUT_SECONDS: float = 30.0
    # Phase 0.5 - Langfuse SDK-operation flushes are fire-and-forget; this is
    # the maximum time the background task may spend before it is abandoned.
    LANGFUSE_FLUSH_TIMEOUT_SECONDS: float = 5.0
    MAX_TASK_ARTIFACT_BYTES: int = 25 * 1024 * 1024
    MAX_TASK_ARTIFACT_COUNT: int = 20
    MAX_TOKENS_PER_TASK: int = 60_000
    MAX_COST_USD_PER_TASK: float = 2.0
    MAX_PLATFORM_TOKENS_PER_USER_DAILY: int = 1_000_000
    MAX_PLATFORM_COST_USD_PER_USER_DAILY: float = 10.0
    ESTIMATED_INPUT_COST_PER_1K_TOKENS_USD: float = 0.001
    ESTIMATED_OUTPUT_COST_PER_1K_TOKENS_USD: float = 0.002
    ESTIMATED_EMBEDDING_COST_PER_1K_TOKENS_USD: float = 0.00002
    SANDBOX_DOCKER_IMAGE: str = "sac-sandbox:latest"
    SANDBOX_DOCKER_RUNTIME: Optional[str] = None  # "runsc" for gVisor
    SANDBOX_DOCKER_NETWORK: str = "host"     # "host" in dev, custom bridge in prod
    SANDBOX_MEMORY: str = "256m"
    SANDBOX_CPU: float = 0.5
    SANDBOX_USER: str = "sandbox"
    SANDBOX_DOCKER_TIMEOUT: int = 60
    STRICT_TELEMETRY: bool = False

    # --- Platform LLM routing (Phase 1: LLMGateway) ---
    # Ordered platform API keys used for platform-managed calls. The gateway
    # rotates over this list (RedisKeyPool) and falls back to OPENAI_API_KEY
    # when empty. Env format: JSON list ('["sk-...", "sk-..."]') or a plain
    # comma-separated string ("sk-...,sk-...") — both are accepted.
    PLATFORM_API_KEYS: list[str] = []
    # Optional OpenAI-compatible base URL for the platform keys (e.g. a
    # self-hosted OpenAI-compatible endpoint). None = the provider default.
    PLATFORM_BASE_URL: Optional[str] = None
    # Ordered fallback routes tried (platform calls only) after the primary
    # platform route fails with a retryable error. Each entry is a dict:
    # {"provider": "openai", "base_url": "...", "api_keys": ["..."],
    #  "model": "..."} ("api_key" singular is also accepted).
    PLATFORM_FALLBACK_ROUTES: list[dict] = []
    LLM_CLIENT_POOL_MAXSIZE: int = 64
    LLM_KEY_POOL_COOLDOWN_SECONDS: int = 60
    LLM_KEY_POOL_MAX_STRIKES: int = 2
    LLM_RETRY_MAX_ATTEMPTS: int = 3
    LLM_RETRY_BASE_DELAY_SECONDS: float = 0.5
    LLM_RETRY_MAX_DELAY_SECONDS: float = 30.0

    ENCRYPTION_KEY: Optional[str] = None

    @field_validator("PLATFORM_API_KEYS", mode="before")
    @classmethod
    def _parse_platform_api_keys(cls, value):
        """Accept a JSON list or a plain comma-separated env string."""
        if isinstance(value, str):
            text = value.strip()
            if not text:
                return []
            if text.startswith("["):
                import json

                return [str(item) for item in json.loads(text)]
            return [item.strip() for item in text.split(",") if item.strip()]
        return value

    @field_validator("AGENT_MODES_ENABLED", mode="before")
    @classmethod
    def _parse_agent_modes_enabled(cls, value):
        """Accept ``normal`` / ``normal,plan`` / JSON list from env."""
        if isinstance(value, str):
            text = value.strip()
            if not text:
                return ["normal"]
            if text.startswith("["):
                import json

                parsed = json.loads(text)
                return [str(item).strip().lower() for item in parsed if str(item).strip()]
            return [item.strip().lower() for item in text.split(",") if item.strip()]
        return value

    @field_validator("CITATION_MODE_DEFAULT", mode="before")
    @classmethod
    def _normalize_citation_mode_default(cls, value):
        """Soft-validate: only "verified" opts in, anything else is "off"."""
        if isinstance(value, str) and value.strip().lower() == "verified":
            return "verified"
        return "off"

    @field_validator("PLATFORM_FALLBACK_ROUTES", mode="before")
    @classmethod
    def _parse_platform_fallback_routes(cls, value):
        """Accept a JSON list; a plain string is a config error, not a silent drop."""
        if isinstance(value, str):
            text = value.strip()
            if not text:
                return []
            import json

            parsed = json.loads(text)
            if not isinstance(parsed, list):
                raise ValueError("PLATFORM_FALLBACK_ROUTES must be a JSON list")
            return parsed
        return value

    @model_validator(mode="after")
    def warn_on_legacy_engine_value(self):
        # Phase 4 review: the legacy engine no longer exists, so a stale
        # env value naming it must not silently look like a rollback.
        if str(self.AGENT_RUNTIME_ENGINE).strip().lower() != "native":
            logger.warning(
                "AGENT_RUNTIME_ENGINE=%r is ignored since Phase 4; the "
                "native agent loop is the only engine. Rollback requires "
                "reverting the Phase 4 commit (see docs/CANARY_RUNBOOK.md).",
                self.AGENT_RUNTIME_ENGINE,
            )
        return self

    @model_validator(mode="after")
    def require_independent_production_encryption_key(self):
        if self.APP_ENV == "prod":
            if not self.ENCRYPTION_KEY:
                raise ValueError("ENCRYPTION_KEY is required in production")
            try:
                Fernet(self.ENCRYPTION_KEY.encode("utf-8"))
            except Exception as exc:
                raise ValueError("ENCRYPTION_KEY must be a valid Fernet key in production") from exc
            if self.ENCRYPTION_KEY == self.JWT_SECRET_KEY:
                raise ValueError("ENCRYPTION_KEY must be independent from JWT_SECRET_KEY")
            if self.SANDBOX_RUNTIME != "runner":
                raise ValueError("SANDBOX_RUNTIME must be 'runner' in production")
            if not self.SANDBOX_RUNNER_URL or not self.SANDBOX_RUNNER_TOKEN:
                raise ValueError("SANDBOX_RUNNER_URL and SANDBOX_RUNNER_TOKEN are required in production")
            if not self.INTERNAL_SDK_BASE_URL or not self.INTERNAL_SDK_TOKEN_SECRET:
                raise ValueError("INTERNAL_SDK_BASE_URL and INTERNAL_SDK_TOKEN_SECRET are required in production")
        elif self.SANDBOX_RUNTIME == "local" and not self.SANDBOX_ALLOW_LOCAL_SUBPROCESS:
            # Kept opt-in for development/test only; production is rejected above.
            raise ValueError("Set SANDBOX_ALLOW_LOCAL_SUBPROCESS=true to enable the local development runner")
        return self

    # Optional cross-encoder reranking
    RERANKER_MODEL_NAME: Optional[str] = None
    RERANKER_MAX_CANDIDATES: int = 50
    RERANKER_BATCH_SIZE: int = 16
    RERANKER_CACHE_SIZE: int = 2

    @property
    def DATABASE_URL(self) -> str:
        return URL.create(
            "postgresql+psycopg",
            username=self.DB_USER,
            password=self.DB_PASSWORD,
            host=self.DB_HOST,
            port=self.DB_PORT,
            database=self.DB_NAME,
        ).render_as_string(hide_password=False)

    model_config = ConfigDict(
        env_file=str(BASE_DIR / (".env.test" if APP_ENV == "test" else ".env")),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=True,
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
