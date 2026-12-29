# 08 — LLM Provider / Gateway / BYOK

> Một cửa duy nhất gọi mọi LLM: gateway (stream/complete, retry, fallback route, circuit breaker, watchdog) trên nền `core/llm` (resolver chọn route = platform key pool hoặc BYOK của user, catalog provider, pricing, usage tracking) + 3 adapter provider.
> ← INDEX: [README.md](README.md)

## 1. Việc của node này

- Node này **làm**: phân giải "user này + model này → route thật" (`resolve_llm_route`), gọi provider qua adapter tương ứng (OpenAI-compat/Anthropic/Google), retry có backoff + đổi route dự phòng, ngắt mạch khi provider hỏng, watchdog chống stream treo, ghi usage/token/cost, quản lý key của user (BYOK, mã hoá) và discovery model.
- Node này **không làm**: prompt (ở [14](14-agent-tools.md) `.txt`); ngân sách theo gói user (ở [10](10-agent-runtime.md) `budget_service` — node này chỉ ghi usage để budget tiêu thụ).

## 2. Kiến trúc hai tầng (rất quan trọng)

| Tầng | Thư mục | Vai trò |
|---|---|---|
| Lõi domain | `app/core/llm/` | Logic thật: `resolver` (chọn route), `catalog` (provider/model capability), `types` (route config, stream chunk, lỗi chuẩn hoá), `retry`, `circuit_breaker`, `key_pool`, `client_pool`, `context_window`, `pricing`, `usage_tracking`, `watchdog`, `adapters/*` |
| Tầng service | `app/services/llm/` | `gateway.py` (entry point duy nhất) + các **shim re-export mỏng** sang `core/llm` (`types.py`, `retry.py`, `adapters/*`, `key_pool.py`, `client_pool.py`, `circuit_breaker.py`, `watchdog.py`, `resolver.py`) + service thật: `catalog_service`, `llm_model_service`, `model_discovery_service`, `usage_ledger` |

> Code cũ import từ `app.services.llm.*`; code lõi nằm ở `app/core/llm/*`. Khi sửa logic phải sửa ở `core/llm`, KHÔNG sửa bản shim (chúng chỉ re-export). `app/core/llm_factory.py` là factory cũ tìm-times client trực tiếp theo route đã resolve — đường chính hiện nay là qua gateway.

## 3. File chính

| File | Vai trò | Entry quan trọng |
|---|---|---|
| `app/services/llm/gateway.py` | **Entry point duy nhất**: `complete`/`stream`, chuẩn hoá tools, fallback routes, timeout theo profile | `LLMGateway`, `get_llm_gateway`, `prepare_gateway_call` |
| `app/core/llm/resolver.py` | Chọn route: BYOK của user trước (từ `ResolvedLLMConfig`), không có thì platform key pool; parse fallback routes | `resolve_llm_route`, `_byok_route`, `_platform_keys` |
| `app/core/llm/types.py` | Kiểu chuẩn hoá: `LLMRouteConfig`, `PreparedLLMCall`, `LLMStreamChunk`, `LLMError`/`LLMFailureCode`, redact secret | `normalize_provider`, `redact_secrets`, `key_fingerprint` |
| `app/core/llm/catalog.py` | Catalog provider/model: hỗ trợ tool-calling, reasoning efforts | `PROVIDER_CATALOG`, `supports_tool_calling`, `supported_reasoning_efforts` |
| `app/core/llm/adapters/openai_compat.py` | Adapter OpenAI (và mọi provider tương thích OpenAI): chuẩn hoá messages/tools/usage | `OpenAICompatAdapter`, `normalize_messages` |
| `app/core/llm/adapters/anthropic.py` | Adapter Anthropic (messages API, thinking, tool_use) | `AnthropicAdapter` |
| `app/core/llm/adapters/google.py` | Adapter Google/Gemini (contents, function calls, thinking config) | `GoogleAdapter` |
| `app/core/llm/retry.py` | Phân loại lỗi retry được/không, backoff+jitter, `Retry-After`, nhận diện context-overflow, chạy với fallback routes | `run_with_retry`, `call_with_fallback_routes`, `is_context_overflow_error` |
| `app/core/llm/circuit_breaker.py` | Ngắt mạch theo (provider, model/key): đóng mạch khi lỗi liên tiếp, half-open thăm dò | `CircuitBreakerRegistry`, `breaker_key_for_route` |
| `app/core/llm/key_pool.py` | Pool key platform: in-memory + Redis (`RedisKeyPool`), cooldown/strike, chọn key xoay vòng | `get_default_key_pool`, `primary_api_key` |
| `app/core/llm/client_pool.py` | Pool httpx client theo route, timeout theo profile, đóng khi shutdown | `AsyncClientPool`, `timeout_for_profile` |
| `app/core/llm/context_window.py` | Độ dài ngữ cảnh hiệu dụng của model (dùng cho compaction [09](09-chat-sessions-streaming.md)) | `resolve_effective_context_window` |
| `app/core/llm/pricing.py` | Ước lượng giá theo model (bảng tĩnh + fallback theo token) | `estimate_cost_usd`, `lookup_price` |
| `app/core/llm/usage_tracking.py` | Thu usage token trong phạm vi chạy (contextvar), gắn nhãn node | `token_usage_scope`, `record_usage`, `TokenUsageCollector` |
| `app/core/llm/watchdog.py` | Canh stream: quá hạn không chunk mới → đóng, phân biệt lỗi timeout | `watch_stream` |
| `app/core/encryption.py` | Mã hoá/giải mã API key user lưu DB (Fernet-style; key từ `ENCRYPTION_KEY` hoặc suy từ JWT secret ở dev) | `encrypt_api_keys`, `decrypt_api_keys` |
| `app/core/rate_limiter.py` | Rate limit Redis cho upload và các cổng tốn kém | `RedisRateLimiter` |
| `app/services/user/user_llm_key_service.py` | CRUD key BYOK của user (mã hoá lúc lưu), refresh danh sách model | `UserLLMKeyService`, `_sanitize_discovered_models` |
| `app/services/user/llm_key_resolver.py` | Giải mã key BYOK thành `ResolvedLLMConfig` cho resolver | `resolve_user_llm_config`, `ResolvedLLMConfig` |
| `app/services/llm/usage_ledger.py` | Ghi `llm_usage_calls` xuống DB (ngoài luồng chính, qua `run_db_task` của [10](10-agent-runtime.md)) | `persist_usage_records` |
| `app/services/llm/catalog_service.py` | API catalog cho FE | `LlmCatalogService` |
| `app/services/llm/llm_model_service.py` | Liệt kê model platform (OpenAI/Anthropic/Ollama/IBM) cho UI chọn model | `ModelService` |
| `app/services/llm/model_discovery_service.py` | Discovery model từ base URL + key bất kỳ (kể cả BYOK của user): validate URL chống SSRF | `ModelDiscoveryService` |
| `app/api/controllers/llm_catalog.py` | `GET /` catalog provider | `list_llm_providers` |
| `app/api/controllers/llm_discovery.py` | `POST /models` discovery | `discover_models` |
| `app/api/controllers/models.py` | `POST /openai`, `/anthropic`, `/ibm`; `GET /ollama` | `get_openai_models`... |
| `app/api/controllers/user_llm_keys.py` | `GET/POST /`, `PATCH /{id}`, `POST /{id}/discover-models`, `DELETE /{id}` | `create_llm_key`, `refresh_discovered_models` |
| `app/models/user_llm_key.py` | Bảng `user_llm_keys` (key đã mã hoá, discovered_models, is_active) | `UserLLMKey` |
| `app/models/llm_usage_call.py` | Bảng `llm_usage_calls` | `LlmUsageCall` |
| `app/repositories/user_llm_key.py` | Repository key | `UserLLMKeyRepository` |
| `app/schemas/dto/user_llm_key.py` | DTO BYOK | `UserLLMKeyCreate`, `UserLLMKeyResponse` |
| `app/schemas/dto/llm_catalog.py` / `llm_discovery.py` / `models.py` | DTO catalog/discovery/model options | `LlmModelDiscoveryRequest`, `ModelOption` |
| `app/core/llm_factory.py` | Factory cũ tạo client từ route đã resolve | `get_llm_client` |

## 4. Flow một lời gọi

```
Caller → prepare_gateway_call(cfg, caller, tools, byok...)   # bơm thông tin user/key/model
       → resolve_llm_route()                                  # BYOK(user) ưu tiên, fallback = platform pool
       → gateway: chọn adapter theo provider
       → run_with_retry (backoff, tôn trọng Retry-After) + circuit breaker
       → (stream) watch_stream canh timeout từng chunk
       → lỗi không retry được / hết lần thử → thử fallback route (call_with_fallback_routes)
       → record_usage() vào collector → usage_ledger ghi DB (budget ở 10 tiêu thụ)
```

Lỗi chuẩn hoá về `LLMError` + `LLMFailureCode` (`auth`, `rate_limit`, `timeout`, `context_overflow`, ...) — caller ở [09](09-chat-sessions-streaming.md)/[13](13-agent-steps.md) rẽ nhánh theo code này (đặc biệt `is_context_overflow_error` để kích hoạt compaction recovery).

## 5. Invariants / gotchas

- **Một cửa duy nhất**: ngoài `core/llm/adapters/`, không ai gọi SDK provider trực tiếp. Cần LLM ở đâu mới: `get_llm_gateway()` hoặc `prepare_gateway_call` ([14](14-agent-tools.md) `llm_helpers.py` là mẫu).
- BYOK chỉ áp dụng khi user có key hợp lệ cho đúng provider; model không có trong key BYOK vẫn rơi về platform (nếu policy cho phép) — kiểm tra capability bằng `catalog.supports_tool_calling` trước khi gửi tools.
- Secret không bao giờ vào log/usage: mọi chuỗi đi qua `redact_secrets`; key hiển thị cho user luôn bị che.
- `usage_ledger` ghi bất đồng bộ ngoài luồng chính: lỗi ghi usage không được làm hỏng câu trả lời (best-effort qua `run_db_task`).
- Circuit breaker + key pool là state trong process/Redis theo route: nhiều worker = mỗi worker một breaker riêng (ok vì key pool Redis dùng chung).

## 6. Liên kết graph

- **Upstream**: mọi node cần LLM — [04](04-ingestion.md) summary, [09](09-chat-sessions-streaming.md), [13](13-agent-steps.md), [14](14-agent-tools.md), [15](15-memory.md) embedding/consolidation, [17](17-guardrails-sandbox.md).
- **Downstream**: [02](02-auth-users-settings.md) settings provider mặc định + user; [06](06-embeddings-vectorstore.md) key-pool cho embedding sync; [19](19-data-layer.md) models; [01](01-bootstrap-config.md) settings timeout/pricing.

### Phụ lục: file shim thuộc node

Các file sau ở tầng service chỉ re-export từ `core/llm` (không chứa logic riêng, sửa logic ở bản `core/llm` tương ứng): `app/services/llm/types.py`, `app/services/llm/retry.py`, `app/services/llm/resolver.py`, `app/services/llm/key_pool.py`, `app/services/llm/client_pool.py`, `app/services/llm/circuit_breaker.py`, `app/services/llm/watchdog.py`, `app/services/llm/adapters/anthropic.py`, `app/services/llm/adapters/google.py`, `app/services/llm/adapters/openai_compat.py`. File khởi tạo package: `app/core/llm/__init__.py`, `app/core/llm/adapters/__init__.py`, `app/services/llm/__init__.py`, `app/services/llm/adapters/__init__.py`. DTO liệt kê gộp ở bảng trên gồm đủ: `app/schemas/dto/llm_discovery.py`, `app/schemas/dto/models.py`.

## 7. Test liên quan

`tests/test_llm_gateway_contract.py`, `tests/test_llm_resolver.py`, `tests/test_llm_provider_catalog.py`, `tests/test_llm_circuit_breaker.py`, `tests/test_llm_client_pool.py`, `tests/test_llm_native_adapters.py`, `tests/test_llm_model_discovery.py`, `tests/test_llm_pricing.py`, `tests/test_llm_reasoning_effort.py`, `tests/test_llm_timeout_budgets.py`, `tests/test_llm_watchdog_retry.py`, `tests/test_llm_gateway_error_paths.py`, `tests/test_byok.py`, `tests/test_user_llm_keys.py`, `tests/test_redis_key_pool.py`, `tests/test_token_usage_tracking.py`
