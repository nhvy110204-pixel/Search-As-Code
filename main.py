import logging
import os
import sys
import time
import asyncio
import urllib.request

from app.core.logger import configure_utf8_stdio

configure_utf8_stdio()

# Root logging: without this, app loggers propagate to the lastResort handler
# (WARNING+ only, legacy console encoding) and INFO diagnostics are lost.
# Note: logging.basicConfig(encoding=...) only applies when filename is set, so
# we reconfigure sys.stderr to UTF-8 above and attach a StreamHandler explicitly.
logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(name)s %(levelname)s %(message)s",
    handlers=[logging.StreamHandler(sys.stderr)],
    force=True,
)

from fastapi import FastAPI, Request
from fastapi.exceptions import ResponseValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from app_environment import AppEnvironment
from app.api.routes import routers
from app.config.settings import settings
from app.core.database import SessionLocal
from app.core.llm.client_pool import close_default_client_pool
from app.observability.metrics import init_metrics
from app.observability.tracing import init_tracing
from app.services.chat.stream import ChatStreamService
from app.services.rag.reranker import warmup_reranker

logger = logging.getLogger(__name__)

app = FastAPI(debug=settings.APP_DEBUG)


class ASGIRequestLoggingMiddleware:
    """Pure ASGI Logging Middleware: Thay thế BaseHTTPMiddleware,

    đo lường chính xác tốc độ phản hồi mà không block stream.
    """
    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        start_perf = time.perf_counter()
        status_code = 500

        async def send_wrapper(message):
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            process_time = (time.perf_counter() - start_perf) * 1000
            client = scope.get("client")
            client_host = client[0] if client else "unknown"
            
            logger.info(
                "[REQUEST] %s - %s %s - Status: %s - Time: %.2fms",
                client_host,
                scope.get("method"),
                scope.get("path"),
                status_code,
                process_time,
            )


# --- Khởi chạy cấu trúc Middleware thứ tự chuẩn Production ---
app.add_middleware(ASGIRequestLoggingMiddleware)

# Khởi tạo sớm tầng Metrics (Bao gồm việc mount endpoint /metrics)
try:
    init_metrics(app)
except Exception:
    logger.exception("Failed to initialize metrics; continuing without metrics")


@app.on_event("startup")
async def _init_tracing_on_startup():
    try:
        # Khởi chạy Tracing độc lập ở vòng đời startup giúp tránh nghẽn I/O
        init_tracing()
    except Exception:
        logger.exception("Failed to initialize tracing; continuing without tracing")


@app.on_event("shutdown")
async def _close_llm_clients_on_shutdown():
    # Phase 1: close every pooled AsyncOpenAI client owned by LLMGateway.
    try:
        await close_default_client_pool()
    except Exception:
        logger.exception("Failed to close pooled LLM clients on shutdown")


@app.on_event("startup")
async def _reap_stale_chat_streams_on_startup():
    # Settle runs left STREAMING by a lost worker/previous process so
    # they terminate deterministically instead of blocking resume with
    # 409 forever. Lazy reclaim on resume covers anything this misses.
    try:
        service = ChatStreamService(db=SessionLocal(), session_factory=SessionLocal)
        reaped = await asyncio.to_thread(service.reap_stale_streaming_runs)
        if reaped:
            logger.info("Reaped %s stale chat stream run(s) on startup", reaped)
    except Exception:
        logger.exception("Failed to reap stale chat streams on startup")


@app.on_event("startup")
async def _warmup_reranker_on_startup():
    # A configured model alone does not enable its latency cost; preload only when opted in.
    if not settings.RERANKER_ENABLED or not settings.RERANKER_PRELOAD:
        return
    try:
        await asyncio.to_thread(warmup_reranker)
    except Exception:
        logger.exception("Failed to preload reranker; continuing with fallback mode")


# --- CORS Configurations ---
if AppEnvironment.is_local_env(settings.APP_ENV):
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Error-Code"],
    )
elif AppEnvironment.is_remote_env(settings.APP_ENV):
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=settings.ALLOWED_ORIGIN_REGEX,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Error-Code"],
    )

app.include_router(routers.api_router)


@app.exception_handler(ResponseValidationError)
async def handle_response_validation_error(request: Request, exc: ResponseValidationError) -> JSONResponse:
    """Trả lỗi 500 có CORS headers thay vì để exception nổi lên ServerErrorMiddleware."""
    logger.error(
        "Response validation failed: method=%s path=%s",
        request.method,
        request.url.path,
    )
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


@app.get("/")
def read_root():
    return {"message": "BASE APP API", "version": "1.0.0"}


@app.get("/health")
def health_check():
    return {"status": "healthy"}


@app.get("/health/ready")
def readiness_check():
    checks: dict[str, str] = {}
    try:
        from sqlalchemy import text
        from app.core.database import engine
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        checks["postgres"] = "ok"
    except Exception:
        logger.exception("Readiness probe failed for PostgreSQL")
        checks["postgres"] = "error"
    try:
        from app.services.core.redis_service import redis_cache_service
        if not redis_cache_service.redis or not redis_cache_service.redis.ping():
            raise RuntimeError("Redis ping returned false")
        checks["redis"] = "ok"
    except Exception:
        logger.exception("Readiness probe failed for Redis")
        checks["redis"] = "error"
    try:
        from app.core.qdrant import qdrant_manager
        qdrant_manager.client.get_collections()
        checks["qdrant"] = "ok"
    except Exception:
        logger.exception("Readiness probe failed for Qdrant")
        checks["qdrant"] = "error"
    if settings.SANDBOX_RUNTIME == "runner":
        try:
            if not settings.SANDBOX_RUNNER_URL:
                raise RuntimeError("Runner URL is not configured")
            with urllib.request.urlopen(
                f"{settings.SANDBOX_RUNNER_URL.rstrip('/')}/health", timeout=2
            ) as response:
                checks["sandbox_runner"] = "ok" if response.status == 200 else "error"
        except Exception:
            logger.exception("Readiness probe failed for sandbox runner")
            checks["sandbox_runner"] = "error"
    if all(value == "ok" for value in checks.values()):
        return {"status": "ready", "checks": checks}
    from fastapi import HTTPException
    raise HTTPException(status_code=503, detail={"status": "not_ready", "checks": checks})
