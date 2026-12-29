# 01 — Bootstrap, Config, Runtime-config

> Khởi động ứng dụng, cấu hình tĩnh (`Settings`), cấu hình động lúc chạy (runtime config), mount toàn bộ router và Celery app.
> ← INDEX: [README.md](README.md)

## 1. Việc của node này

- Node này **làm**: tạo FastAPI app (`main.py`), đọc toàn bộ env vào một `Settings` duy nhất, mount router `/api/v1`, khởi tạo tracing/metrics, warmup reranker, reap stale chat stream khi startup, đóng LLM client khi shutdown; cung cấp runtime-config đọc/ghi qua DB+Redis không cần restart.
- Node này **không làm**: nghiệp vụ nào cả. Đừng xử lý logic trong `main.py` hay controller — logic nằm ở service của node sở hữu domain đó.

## 2. File chính

| File | Vai trò | Entry quan trọng |
|---|---|---|
| `main.py` | FastAPI app, lifespan startup/shutdown, `/health`, `/health/ready`, request-logging middleware | `_init_tracing_on_startup`, `_warmup_reranker_on_startup`, `_reap_stale_chat_streams_on_startup`, `_close_llm_clients_on_shutdown` |
| `app_environment.py` | Chuẩn hoá biến môi trường theo `APP_ENV` trước khi settings đọc | — |
| `app/config/settings.py` | **Nguồn cấu hình tĩnh duy nhất** (~226 field, pydantic-settings, đọc `.env`) | `Settings`, `get_settings()` |
| `app/config/plans.py` | Giới hạn theo gói user (free/enterprise...): stream đồng thời, daily limit, token/cost trần | `PlanLimits`, `get_plan` |
| `app/api/routes/routers.py` | Mount tất cả controller dưới prefix `/api/v1` | `api_router` |
| `app/core/database.py` | Engine + `SessionLocal` + dependency `get_db` | `get_db` |
| `app/tasks/celery_app.py` | Celery app + queue routing; xem [21](21-background-tasks.md) | `celery_app` |
| `app/services/admin/runtime_config_service.py` | **Runtime config**: snapshot từ DB `system_configs` + Redis cache, `get_runtime_bool/str`, invalidate cache | `RuntimeConfigService`, `get_runtime_snapshot`, `invalidate_runtime_config_cache` |
| `app/api/controllers/admin_runtime_config.py` | API admin đọc/sửa runtime config (cần quyền admin) | `GET ''`, `PATCH ''` |
| `app/models/system_config.py` | Bảng `system_configs` | `SystemConfig` |
| `app/repositories/system_config.py` | Repository cho runtime config | `SystemConfigRepository` |
| `app/schemas/dto/runtime_config.py` | DTO request/response của runtime config | `RuntimeConfigResponse`, `RuntimeConfigUpdate` |

## 3. Flow khởi động

1. `app_environment.py` chuẩn hoá env → `main.py` tạo app, import chuỗi `app.api.routes` (mount [mọi controller](README.md#bản-đồ-node)).
2. Startup: init tracing ([18](18-observability-audit.md)) → warmup reranker nếu `RERANKER_PRELOAD` ([07](07-retrieval-search-citations.md)) → reap stale chat stream run ([09](09-chat-sessions-streaming.md)) → (tuỳ chọn) kiểm tra sandbox runner.
3. Mỗi request: `ASGIRequestLoggingMiddleware` + metrics middleware ([18](18-observability-audit.md)).
4. Shutdown: đóng LLM HTTP client pool ([08](08-llm-provider-gateway.md) `client_pool`).

## 4. Cấu hình

- Tĩnh: mọi thứ qua `settings.<FIELD>` trong `app/config/settings.py` (đọc từ `.env`, mẫu ở `backend/.env.production.example`). Field được gom theo nhóm: app/auth JWT, DB, Redis, Celery, Qdrant, embedding, LLM gateway timeout, chat stream, memory, sandbox, metrics/tracing/Langfuse, rate limit. Bảng đầy đủ 226 trường (kiểu + giá trị mặc định): [`reference-env.md`](reference-env.md) — sinh tự động, đừng sửa tay.
- Động: key nào hay đổi lúc vận hành (feature flag agent, timeout...) → dùng `get_runtime_bool("KEY", default)` thay vì `settings.KEY`; ghi qua admin API → `RuntimeConfigService` ghi DB + invalidate Redis. Pattern: `RuntimeConfigService.invalidate_runtime_config_cache()`.

## 5. Invariants / gotchas

- Thêm controller mới: khai báo trong controller, **bắt buộc** mount trong `app/api/routes/routers.py`, nếu không route không tồn tại dù code đúng.
- `Settings` là singleton qua `get_settings()` — sửa `.env` cần restart process trừ key thuộc runtime-config.
- Kế hoạch giới hạn (`plans.py`) đọc từ `settings` dạng `PLAN_<TIER>_*`; đổi tier mặc định phải kiểm tra [02](02-auth-users-settings.md) quota/usage.

## 6. Liên kết graph

- **Xuốngstream (dùng)**: tất cả node — `settings` được import khắp nơi (xem [20](20-api-layer-crosscutting.md)); `main.py` gọi [09](09-chat-sessions-streaming.md) (reap), [07](07-retrieval-search-citations.md) (reranker warmup), [18](18-observability-audit.md).
- **Upstream (nơi gọi vào)**: process entrypoint (`uvicorn main:app`) và Celery worker ([21](21-background-tasks.md)).

## 7. Test liên quan

`tests/test_admin_runtime_config.py`, `tests/test_runtime_flag.py`
