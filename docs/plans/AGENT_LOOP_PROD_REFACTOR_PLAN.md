# Kế Hoạch Refactor Agent Loop & LLM Runtime Chuẩn Production cho RAGFlash

> Tài liệu kế hoạch kỹ thuật chi tiết để chuyển đổi hệ thống **Search-as-Code (SaC) Agent Loop** và tầng gọi **LLM** của RAGFlash từ trạng thái phân mảnh hiện tại (4 đường gọi LLM + **LiteLLM Proxy** + `LangGraph StateGraph` / `astream_events` / `RedisSaver`) sang kiến trúc **No-LiteLLM Unified LLMGateway + Pure-Python Event-Driven Agent Loop** đạt chuẩn production.
>
> **Nguồn tham chiếu kiến trúc đã đối chiếu trực tiếp từ codebase trong workspace:**
> - **RAGFlash (`backend/`, `runner/`):** hiện trạng 6 tầng, `LangGraph` nodes, `ChatStreamService`, `SandboxExecutor`, `internal_sdk.py`, `Langfuse`/`OTel`/`Prometheus`, cấu hình Docker `litellm`.
> - **DeepTutor (`DeepTutor/deeptutor/`):** `LoopHost` + `run_agentic_loop`, `StreamBus`, `labeled_step` idle watchdog & usage trailer grace, `provider_factory` + `provider_core/` native adapters, event-loop LRU pool, `KeyPool`.
> - **deepseek-harness (`deepseek-harness/packages/`):** `ReactLoopAgent` Turn/Step state machine, `PreparedLlmCall` snapshot, `LlmAdapter` contract, `LlmFailure` taxonomy (`maxRetries: 0` ở SDK), `AssistantStreamAttempt`, `ToolCallRecovery` & interrupted settlement, capability projection khi đổi model giữa phiên.

---

## 1. Mục tiêu & Quyết định Kiến trúc Cốt lõi

### 1.1. Mục tiêu Production
1. **Loại bỏ hoàn toàn LiteLLM Proxy và hợp nhất 100% đường gọi LLM** về một `LLMGateway` duy nhất dùng **Native Provider Adapters + Redis-backed KeyPool + Fallback Router** cho cả platform-managed calls và **BYOK** multi-tenant.
2. **Thay thế `LangGraph StateGraph` / `astream_events` / `RedisSaver`** bằng **Agent Loop thuần Python (`asyncio`)** minh bạch, kiểm soát hủy đa tầng theo thời gian thực, phân tách rõ lỗi hạ tầng LLM với kết luận thiếu bằng chứng, và không phụ thuộc breaking changes của LangChain/LangGraph hay yêu cầu RedisJSON/RediSearch của `RedisSaver`.
3. **Observability đồng nhất & Non-blocking:** hợp nhất Prometheus metrics, OpenTelemetry, bảng PostgreSQL `Trace`/`Span`, và Langfuse SDK mà không chặn event loop của FastAPI.
4. **Bảo toàn 100% hợp đồng SSE công khai & quy tắc bảo mật/trích dẫn** hiện tại của RAGFlash, triển khai theo feature flag (`AGENT_RUNTIME_ENGINE=langgraph|native`) để canary và rollback an toàn.
5. **Tuân thủ nghiêm quy tắc 6 tầng & thứ tự bottom-up** trong [`PROJECT_ARCHITECTURE.md`](./PROJECT_ARCHITECTURE.md).

### 1.2. Giữ gì – Bỏ gì – Học gì?

| Thành phần | Quyết định | Lý do kỹ thuật |
|---|---|---|
| **LiteLLM Proxy** (`ragflash-litellm`, `litellm-config.yaml`) | **LOẠI BỎ HOÀN TOÀN** | Hiện chỉ bọc 4 model OpenAI đơn; `sandbox-runner` vốn đã cô lập trên mạng `sandbox-internal` và gọi qua `internal_sdk.py` nên không cầm API key. Bỏ proxy giúp giảm 1 container, giảm network hop, tránh proxy che `Retry-After` / `reasoning_content` / lỗi stream, và thống nhất cùng kiến trúc với BYOK. |
| **Pool LLM & Adapters kiểu DeepTutor** (`provider_factory.py`, `provider_core/`, `keypool.py`) | **ÁP DỤNG & NÂNG CẤP CHO PROD** | Mượn pattern event-loop LRU connection pool (tăng `maxsize` cho multi-tenant, tuyệt đối không mutate `os.environ`) + Native Provider Adapters (`OpenAICompat`, `Anthropic`, `Google/Gemini`). Nâng cấp `KeyPool` thành **Redis-backed KeyPool** để chia sẻ trạng thái 429 cooldown giữa `api` và Celery `worker`. |
| **Agent Loop Framework** (`LangGraph StateGraph`, `RedisSaver`) | **THAY BẰNG PYTHON LOOP THUẦN** (theo lộ trình có flag) | SaC loop thực chất là state machine 8 bước rõ ràng; tự viết giúp kiểm soát cancel ngay cả trong lúc sandbox/LLM treo, loại bỏ `RedisSaver` và `astream_events`. |
| **DeepTutor Pattern** (`loop.py`, `stream_bus.py`, `labeled_step.py`) | **MƯỢN KHUNG CODE PYTHON** | `LoopHost` protocol, `StreamBus` fan-out có `seq` & replay, `transient_model_messages`, `force_finalize`, stream idle watchdog + usage trailer grace window. |
| **deepseek-harness Pattern** (`agent.ts`, `assistant-stream.ts`, `llm/src/`) | **MƯỢN TƯ DUY RELIABILITY & STATE** | `PreparedCall` immutable snapshot, `LlmAdapter` streaming contract chuẩn, `LlmFailure` error taxonomy, `max_retries=0` ở SDK + retry/fallback ở step boundary, cooperative cancellation + `interrupted` settlement, capability projection khi đổi BYOK giữa phiên. |

---

## 2. Kết quả Audit Codebase Hiện Tại (Các Lỗi & Điểm Nghẽn Thực Tế Cần Khắc Phục)

Qua rà soát trực tiếp mã nguồn RAGFlash, có **6 nhóm vấn đề production nghiêm trọng** cần giải quyết trong đợt refactor:

### 2.1. Phân mảnh đường gọi LLM & lệch thứ tự ưu tiên key (4 đường song song)
* [`backend/app/core/llm_factory.py`](./backend/app/core/llm_factory.py): ưu tiên `user_llm_config` (OpenAI / Anthropic / Google) → legacy `user_api_keys["openai"]` → `LITELLM_PROXY_URL` → `OPENAI_API_KEY`.
* [`backend/app/services/chat/providers.py`](./backend/app/services/chat/providers.py#L24-L52) (`OpenAIChatCompletionProvider`): ưu tiên **`OPENAI_API_KEY` trước `LITELLM_PROXY_URL`**, bỏ qua `user_llm_config` (Anthropic/Google BYOK).
* [`backend/app/sdk/high_level/llm.py`](./backend/app/sdk/high_level/llm.py#L10-L88) (`LLMSDK`): bỏ qua `user_llm_config`, nuốt mọi exception thành chuỗi `"LLM Error: ..."` ở `query_llm()`.
* Các điểm khởi tạo client trực tiếp hoặc phụ thuộc cứng `LITELLM_PROXY_*` mỗi request (mất HTTP/TLS keep-alive và gãy khi bỏ LiteLLM):
  * [`backend/app/guardrails/router.py`](./backend/app/guardrails/router.py#L124-L131) (`ChatOpenAI` hardcode `gpt-4o-mini` qua LiteLLM Proxy).
  * [`backend/app/rag/ingestion/handlers/summary_handler.py`](./backend/app/rag/ingestion/handlers/summary_handler.py#L49-L68) (skip toàn bộ summary nếu thiếu `settings.LITELLM_PROXY_KEY`).
  * [`backend/app/rag/embeddings/providers/async_openai_provider.py`](./backend/app/rag/embeddings/providers/async_openai_provider.py#L17-L21) & [`openai_provider.py`](./backend/app/rag/embeddings/providers/openai_provider.py#L17-L21) (chỉ check `LITELLM_PROXY_URL` / `OPENAI_API_KEY`).
  * [`backend/app/services/llm/llm_model_service.py`](./backend/app/services/llm/llm_model_service.py#L34).

### 2.2. Lỗi mồ côi trạng thái DB & thiếu metrics khi hủy / ngắt kết nối trên luồng SaC
* **Lỗi `CancelledError` không đóng run/task:** Ở [`backend/app/services/chat/stream.py`](./backend/app/services/chat/stream.py#L1036-L1037), khi client SSE ngắt kết nối và ASGI ném `asyncio.CancelledError`, khối `except asyncio.CancelledError: raise` **không gọi** `self.outcome.mark_disconnected(...)` (khác với `ChatStreamer` trong [`streamer.py`](./backend/app/services/chat/streamer.py#L143-L148)). Hệ quả là `ChatStreamRun` kẹt ở `STREAMING` và `SACTask` kẹt ở `RUNNING`, gây kẹt quota đồng thời cho đến khi hết TTL.
* **Lỗi stale session trong `ChatStreamOutcomeHandler`:** Ở [`backend/app/services/chat/outcome.py`](./backend/app/services/chat/outcome.py#L153-L171), `_update_outcome` tạo `db = self.session_factory()` mới với `UnitOfWork(db)`, nhưng lại cập nhật `run` qua `self.stream_run_repo.get(...)` / `self.stream_run_repo.update(...)` (gắn với `self.db` của request ban đầu) thay vì `uow.chat_stream_runs`.
* **Thiếu Prometheus metrics trên đường SaC:** `ChatStreamOutcomeHandler` và `ChatStreamService.stream_events` không gọi `record_chat_stream_completed`, `record_chat_stream_failed`, `record_chat_stream_disconnected`, hay `record_sac_task_status` từ [`backend/app/observability/metrics.py`](./backend/app/observability/metrics.py#L283-L315).

### 2.3. Hủy phân tán chậm & Sandbox Runner không thể abort giữa chừng
* [`backend/app/services/chat/stream.py`](./backend/app/services/chat/stream.py#L680-L697) chỉ kiểm tra `is_disconnected()` và `stream_state_manager.is_cancelled(prepared.run_id)` khi có event từ `agent_graph.astream_events(...)`. Khi `SandboxExecutor.execute(...)` đang chạy (tối đa 120s) hoặc LLM bị đứng stream, hệ thống hoàn toàn mù với tín hiệu hủy.
* [`backend/app/guardrails/sandbox.py`](./backend/app/guardrails/sandbox.py#L216-L219) gọi sandbox runner bằng `urllib.request.urlopen(...)` đồng bộ trong `asyncio.to_thread`, còn [`backend/runner/server.py`](./backend/runner/server.py#L41-L81) chưa bắt disconnect/cancel để `proc.kill()` subprocess đang chạy. Nếu user bấm Stop, worker vẫn giữ slot trong [`SandboxSlotLimiter`](./backend/app/services/agent/sandbox_slot_limiter.py) cho tới khi hết timeout.

### 2.4. Che giấu lỗi nhà cung cấp LLM thành "từ chối do thiếu bằng chứng"
* Ở [`backend/app/graph/nodes/reasoner.py`](./backend/app/graph/nodes/reasoner.py#L292-L295), khi `llm.astream(...)` gặp 429 / Timeout / Auth error, node bắt `Exception` thành `model_call_failed = True`, đặt `_pending_code = None` rồi trả về cho `executor_node`.
* [`executor_node`](./backend/app/graph/nodes/executor.py#L26-L33) thấy `code` rỗng liền đánh dấu `is_complete = True` → [`finalizer_node`](./backend/app/graph/nodes/finalizer.py#L575-L590) không có `evidence_records` liền trả về thông báo từ chối thiếu tài liệu, **không kích hoạt `DirectRAGFallbackService` hoặc báo đúng mã lỗi LLM**.
* Các timeout trong [`Settings`](./backend/app/config/settings.py#L143-L144) (`CHAT_PROVIDER_CHUNK_TIMEOUT_SECONDS = 20`, `CHAT_STREAM_TOTAL_TIMEOUT_SECONDS = 120`) chưa được áp dụng lên vòng lặp SaC.
* Ở [`stream.py`](./backend/app/services/chat/stream.py#L1076), nhánh `direct_rag_fallback` truyền `project_id=project_id` (`str`) trong khi nhánh `simple_rag` ở dòng 644 truyền `uuid.UUID(project_id)`.

### 2.5. Tác vụ Sync Blocking I/O nằm trực tiếp trên Async Event Loop
* `planner_node` ([`planner.py`](./backend/app/graph/nodes/planner.py#L137-L149)), `executor_node` ([`executor.py`](./backend/app/graph/nodes/executor.py#L133-L147)), `finalizer_node` ([`finalizer.py`](./backend/app/graph/nodes/finalizer.py#L486-L537)) mở `SessionLocal()` đồng bộ trong hàm `async def`.
* `stream.py` ([`stream.py`](./backend/app/services/chat/stream.py#L739-L751)) gọi `record_task_usage()` (chạy DB `SELECT ... FOR UPDATE` + `commit()`) và `record_platform_daily_usage()` (sync Redis + sync DB `_resolve_plan()`) trên **mỗi** sự kiện `on_chat_model_end`.
* `executor_node` ([`executor.py`](./backend/app/graph/nodes/executor.py#L182)) gọi `flush_sdk_operations_to_langfuse()` đồng bộ (gồm query DB + HTTP `langfuse_client.flush()`).
* [`langfuse_tracing.py`](./backend/app/core/langfuse_tracing.py#L36-L41) ghi đè `os.environ` mỗi lần tạo callback, đồng thời `Trace`/`Span` trong [`app/core/trace.py`](./backend/app/core/trace.py) và `trace_task_span` trong [`app/observability/tracing.py`](./backend/app/observability/tracing.py) chưa được nối đồng bộ vào vòng lặp chính.

---

## 3. Thiết kế Kiến trúc Đích Chuẩn Production

### 3.1. Tổng quan Kiến trúc 2 Lớp Mới (trong Tier 5, tôn trọng Tier 1–4 & Tier 6)

```
Tier 6: app/api/controllers/chat.py (Giữ nguyên DTO & SSE endpoint; thêm optional /steer nếu cần sau)
  │
  ▼
Tier 5: ChatStreamService (app/services/chat/stream.py)
  ├── ChatStreamPreparer / Validator / Idempotency / SemanticCache (Giữ nguyên)
  ├── Runtime Selector (AGENT_RUNTIME_ENGINE = "langgraph" | "native")
  │
  ├── [MỚI] AgentRuntimeEngine (app/services/agent/runtime/)
  │     ├── CancellationController (is_disconnected + Redis cancel + total deadline)
  │     ├── StreamBus (fan-out asyncio.Queue có seq & bounded replay)
  │     ├── AgentLoopRunner (Turn/Step state machine thuần Python)
  │     │     ├── SearchAsCodeHost (LoopHost implementation cho RAGFlash)
  │     │     │     ├── PlanPhase (LTM recall + system prompt)
  │     │     │     ├── ReasonerStep (working memory + code extract + fanout normalization)
  │     │     │     ├── SandboxStep (AST validate + async httpx runner + slot release)
  │     │     │     ├── ExecutionValidatorStep (trusted artifacts + completion_signal)
  │     │     │     ├── ObserverStep (completion / repeated failure / stagnation / max turns)
  │     │     │     ├── FinalizerStep + CitationValidatorStep (bounded 2 retries + repair)
  │     │     │     └── MemoryExtractionStep (async non-fatal post-run)
  │     │     └── TelemetryBridge (Prometheus + OTel + DB Trace/Span + Langfuse async queue)
  │     └── SACEventAdapter (chuyển nội bộ → public SSE contract giữ tương thích 100%)
  │
  └── [MỚI] LLMGateway (app/services/llm/gateway.py)  <── dùng chung cho Chat, SaC, Guardrails, Ingestion, LLMSDK, Embeddings (No LiteLLM)
        ├── CredentialResolver (1 nguồn sự thật duy nhất cho BYOK & Platform routes)
        ├── PreparedLLMCall (immutable snapshot theo turn/run, không đụng os.environ)
        ├── NativeProviderAdapters (OpenAICompat, Anthropic, Google Gemini — chuẩn hoá StreamChunk)
        ├── RedisKeyPool (round-robin + 2-strike 429 cooldown đồng bộ giữa api & worker qua Redis)
        ├── AsyncClientPool (event-loop LRU pool cho httpx/SDK clients, aclose khi evict)
        ├── StreamIdleWatchdog + UsageTrailerGrace (từ DeepTutor)
        ├── LLMFailureClassifier + StepRetryAndFallbackPolicy (từ deepseek-harness; SDK max_retries=0)
        ├── CapabilityProjection (lọc block/ảnh/thinking khi đổi BYOK giữa phiên)
        └── KHÔNG viết custom `BaseChatModel`: nhánh LangGraph (Phase 1–2) để `llm_factory.get_llm_client()` tự build `ChatOpenAI` / `ChatAnthropic` / `ChatGoogleGenerativeAI` chuẩn từ `resolve_llm_route()` + `RedisKeyPool` của gateway (đã chuẩn hoá precedence, key rotation, `max_retries=0`). Tránh wrapper custom vì dễ vướng lỗi vặt về callback / stream chunk / usage metadata của LangChain.
```

### 3.2. Thiết kế Chi tiết Từng Thành phần

#### A. `LLMGateway` (`app/services/llm/` — Không phụ thuộc LiteLLM)
1. **Thứ tự phân giải Credential duy nhất (`resolve_llm_route`):**
   1. `user_llm_config` (từ `UserLLMKey`: `openai`, `openai_compat`, `anthropic`, `google`/`gemini`).
   2. Legacy `user_api_keys["openai"]` (tương thích ngược).
   3. **Platform Managed Routes** (`PLATFORM_LLM_ROUTES` / `PLATFORM_OPENAI_API_KEYS` hoặc `settings.OPENAI_API_KEY`, hỗ trợ khai báo danh sách nhiều key + model dự phòng thay cho `litellm-config.yaml`).
   *Áp dụng thống nhất cho:* SaC loop, `OpenAIChatCompletionProvider`, `LLMSDK` (qua `internal_sdk.py` ở prod), `guardrails/router.py`, `summary_handler.py`, embeddings (`OpenAIEmbeddingProvider`, `AsyncOpenAIEmbeddingProvider`).
   *Bảo mật Sandbox:* Trên production (`SANDBOX_RUNTIME=runner`), container `sandbox-runner` nằm trong mạng `sandbox-internal` (`internal: true`) và gọi qua [`internal_sdk.py`](./backend/app/api/controllers/internal_sdk.py), nên **tuyệt đối không** đưa platform key vào env của subprocess user code.

2. **Native Provider Adapters (`app/services/llm/adapters/`):**
   * Tham khảo `provider_core/` của `DeepTutor` và `LlmAdapter` của `deepseek-harness`, chuẩn hoá tối thiểu 3 adapter chính thức:
     * `OpenAICompatAdapter` (`openai.AsyncOpenAI` cho OpenAI, Azure OpenAI, OpenRouter/DeepSeek/vLLM/Ollama).
     * `AnthropicAdapter` (`anthropic.AsyncAnthropic` cho Claude BYOK/Platform).
     * `GeminiAdapter` (`google-genai` async SDK cho Gemini BYOK/Platform).
   * Mọi adapter đều xuất ra cùng chuẩn `LLMStreamChunk` (`delta_text`, `delta_reasoning`, `tool_calls`, `usage` tách `cache_read_tokens`, `finish_reason`) và nhận `CancellationToken`.

3. **`PreparedLLMCall` Snapshot (học từ `deepseek-harness` `prepareCall()`):**
   * Đầu mỗi turn/run, `ChatStreamService` đóng băng cấu hình thành `PreparedLLMCall` (dataclass `frozen=True`): `route_id`, `provider`, `model`, `base_url`, `is_byok`, `key_fingerprint`, `supports_vision`, `supports_reasoning`, `max_retries`, `chunk_timeout_s`, `fallback_routes`.
   * Tuyệt đối **không** sửa `os.environ` tại runtime (`LANGFUSE_*`, `OPENAI_*`).

4. **Event-Loop-Local Client Pool (học từ `DeepTutor` `provider_factory.py` với chỉnh sửa multi-tenant):**
   * Cache SDK client (`AsyncOpenAI`, `AsyncAnthropic`, v.v.) trong `OrderedDict` khóa theo `(loop_id, provider, base_url, sha256_prefix(api_key), timeout_profile)` với `MAXSIZE = 64` (cấu hình `LLM_CLIENT_POOL_MAXSIZE`), giữ HTTP/2 & TLS keep-alive.
   * Khi evict hoặc shutdown FastAPI lifespan: đặt lịch `await client.close()` an toàn trên đúng event loop sở hữu.

5. **Redis-backed `KeyPool` & Multi-worker Cooldown (nâng cấp từ `DeepTutor` `keypool.py`):**
   * Trong production (`api` + Celery `worker` chạy ở container riêng), trạng thái HTTP 429 cần đồng bộ đa process.
   * Giữ thuật toán round-robin + 2-strike cooldown (`cooldown_s = 60`, vẫn trả key hồi phục sớm nhất khi mọi key đang cooldown để không chặn cứng single-key setup như docstring của [`keypool.py`](./DeepTutor/deeptutor/services/keypool.py#L29-L38)), nhưng lưu `strikes` & `cooldown_until` trên **Redis** theo `sha256_prefix(api_key)` (fallback về in-memory `KeyPool` nếu Redis tạm không khả dụng hoặc trong test).

6. **Streaming Contract, Idle Watchdog, Error Taxonomy & Route Fallback (học từ `DeepTutor` + `deepseek-harness`):**
   * Đặt `max_retries=0` ở lớp SDK HTTP (`AsyncOpenAI(..., max_retries=0)`) để không xảy ra retry ẩn chồng chéo.
   * **Idle Watchdog:** `asyncio.wait_for(iterator.__anext__(), timeout=settings.CHAT_PROVIDER_CHUNK_TIMEOUT_SECONDS)` cho từng chunk; khi đã thấy `finish_reason` mà chưa có usage chunk thì đợi thêm tối đa `1.0s` (`_USAGE_TRAILER_GRACE_TIMEOUT_S` kiểu DeepTutor) rồi đóng stream.
   * **Error Taxonomy (`LLMError` + `LLMFailureCode`):**
     * `RATE_LIMIT` (429, trích xuất `Retry-After` header)
     * `AUTH` (401/403 — không retry)
     * `INVALID_REQUEST` (400/422 — không retry)
     * `TIMEOUT` (connect/read/idle watchdog)
     * `TRANSPORT` / `SERVER` (5xx, connection reset — retryable)
     * `EMPTY_RESPONSE` (stream đóng mà không có content/finish hợp lệ)
     * `ABORTED` (`CancellationToken` kích hoạt)
   * **Step Retry & Fallback Router (thay thế LiteLLM Router):**
     * Lỗi retryable → đánh dấu strike trên `RedisKeyPool`, đổi sang key khác hoặc backoff + full jitter (bị giới hạn bởi `CancellationController`).
     * Với Platform-managed calls: nếu key/provider chính cạn budget retry (`RATE_LIMIT`, `SERVER`, `TIMEOUT`), tự chuyển sang `fallback_routes` kế tiếp (ví dụ sang provider/model dự phòng đã cấu hình) kèm audit/metric ghi nhận fallback. Với BYOK: tôn trọng lựa chọn model của user, không tự ý đổi sang provider trả phí khác của platform.

#### B. Agent Loop Thuần Python (`app/services/agent/runtime/`)
1. **State bất biến rõ ràng (`AgentRunState` tách khỏi LangChain `BaseMessage`):**
   * Chuyển `AgentState` sang dataclass / Pydantic model có cấu trúc rõ:
     * `RunIdentity`: `run_id`, `task_id`, `session_id`, `user_id`, `project_id`, `response_language`, `directive`.
     * `ConversationSlice`: `conversation_history`, `history_evidence`, `history_reuse_approved`, `recalled_memories`.
     * `SearchProgress`: `turns: list[TurnRecord]`, `turn_summaries: list[TurnSummary]`, `current_turn`, `max_turns`, `state_dir`, `evidence_dir`, `state_files`, `selected_evidence`, `selected_evidence_run_id`, `selected_evidence_turn`, `retrieval_artifact_*`, `artifact_recovery_*`, `last_failed_code`, `evidence_reuse_approved`, `coverage_score`, `confidence_score`, `stagnation_counter`, `low_retrieval_counter`.
     * `SynthesisState`: `final_answer`, `evidence`, `evidence_issues`, `validated_evidence`, `citation_validation_results`, `citation_overall_status`, `unverified_claims`, `citation_retry_counter`, `stop_reason`.
     * `MetricsAccumulator`: `total_sdk_calls`, `prompt_tokens`, `completion_tokens`, `cost_usd`, `stage_timings_ms`.

2. **Cooperative `CancellationController` (học `AbortSignal` đa tầng của `deepseek-harness`):**
   * Kết hợp 3 nguồn hủy thành 1 `asyncio.Event` + `cancel_reason` (`"user_cancelled" | "client_disconnected" | "total_timeout" | "budget_exceeded"`):
     1. Background watcher (chu kỳ ngắn ~200–300ms hoặc Redis Pub/Sub `stream_cancel:{run_id}`): kiểm tra `is_disconnected()` và `stream_state_manager.is_cancelled(run_id)`.
     2. Hard deadline task (`settings.CHAT_STREAM_TOTAL_TIMEOUT_SECONDS`).
     3. Budget exceeded trigger từ `record_task_usage` / `record_platform_daily_usage`.
   * Khi hủy được kích hoạt:
     * Hủy ngay LLM async stream đang chờ (`task.cancel()` / đóng response).
     * Hủy ngay HTTP request sang sandbox runner (`httpx.AsyncClient` đóng socket) và gửi/để `runner/server.py` kill subprocess ngay lập tức, sau đó giải phóng `SandboxSlotLimiter` trong `finally`.
     * Luôn chạy **terminal settlement** (ghi `ChatStreamRun`, `SACTask`, `ChatMessage`, audit `chat.cancel`, Prometheus metrics, giải phóng semantic cache lock, dọn `state_dir`/`evidence_dir`).

3. **Tách rõ Lỗi LLM vs Thiếu Bằng chứng (khắc phục lỗi logic ở `reasoner.py`):**
   * Trong `ReasonerStep`, **không được** biến `LLMError` thành `_pending_code = None`.
   * Phân nhánh rõ:
     * `LLMError` retryable ở Turn 1 (chưa có evidence) sau khi hết retry policy → ném lỗi `RecoverableAgentError` để `ChatStreamService` kích hoạt `DirectRAGFallbackService` (nếu `ENABLE_DIRECT_RAG_FALLBACK=True`) hoặc trả về SSE `error` đúng mã (`rate_limited`, `provider_timeout`, `auth_failed`).
     * `LLMError` ở Turn > 1 khi **đã có `selected_evidence` hợp lệ của chính run đó** → có thể chuyển sang `FinalizerStep` với cảnh báo nội bộ để trả lời dựa trên bằng chứng đã thu thập (graceful degradation) thay vì vứt bỏ công sức các turn trước.
     * Chỉ khi model chủ động không xuất code block (và không có lỗi LLM) mới đi vào nhánh hoàn tất bình thường.

4. **`StreamBus` + `AttemptBuffer` (học `DeepTutor` `StreamBus` + `deepseek-harness` `AssistantStreamAttempt`):**
   * Agent loop đẩy sự kiện nội bộ (`AgentEvent`) vào `StreamBus` (hỗ trợ `seq`, backpressure/bounded history, nhiều consumer hoặc bridge sang SSE).
   * Giữ nguyên hợp đồng SSE hiện tại cho frontend:
     `message.created` → `agent.plan` → `agent.code` → `agent.executing` → `agent.sandbox_output` → `agent.debugging` → `agent.thinking` → `agent.validating_citations` → `agent.retrieval` → `message.delta` → `message.done` (hoặc `error`).
   * **Bảo toàn invariant chống ảo giác trích dẫn:** Bản nháp từ `FinalizerStep` vẫn đi qua buffer kiểm tra ở `CitationValidatorStep` trước khi emit `message.delta` chính thức ra client (đúng với kiểm thử `test_sac_api_stream.py`). Khi user cancel giữa chừng, không phát tán nháp chưa kiểm chứng thành câu trả lời hợp lệ; ghi trạng thái `DISCONNECTED` / `CANCELLED` sạch sẽ.

5. **Tối ưu I/O Async & Hợp nhất Observability** *(phần sync DB/Redis/HTTP triển khai sớm ở **Phase 0.5**; phần observability ở **Phase 2b**)*:
   * **Không chạy sync DB / Redis / HTTP trên FastAPI event loop:**
     * Bọc các thao tác DB sync hiện tại (`planner` LTM recall, `executor` SDKOperation count, `finalizer` file/evidence query, `outcome` update, `budget_service` DB update) qua helper `run_db_task(...)` (`asyncio.to_thread` với session riêng ngắn hạn) cho tới khi có async driver nếu muốn nâng cấp thêm.
     * `flush_sdk_operations_to_langfuse` chuyển sang `asyncio.create_task` (hoặc `asyncio.to_thread` fire-and-flush trong `finally` của run, có timeout ngắn để không treo shutdown).
   * **Budget check không giữ lock DB theo từng chunk:** `record_task_usage` & `record_platform_daily_usage` chạy **một lần sau mỗi LLM step hoàn tất** (từ usage chính xác của `LLMGateway`), không gọi mỗi sự kiện nhỏ, và chạy qua `asyncio.to_thread`.
   * **Observability 4-trong-1 từ một `TelemetryRecorder` của Run:**
     1. **PostgreSQL `Trace` + `Span`** (`app/models/trace.py`, `app/models/span.py`, sửa/bọc `trace_span_isolated`).
     2. **Prometheus Metrics** (`record_chat_stream_started/completed/failed/disconnected`, `record_sac_task_status`, `record_chat_pipeline_stage`).
     3. **OpenTelemetry** (`trace_task_span` trong `app/observability/tracing.py`).
     4. **Langfuse SDK** (tạo trace/generation/span trực tiếp bằng client khởi tạo 1 lần với credentials, **không sửa `os.environ`**).

---

## 4. Tác động lên Kiến trúc 6 Tầng (Theo `PROJECT_ARCHITECTURE.md`)

1. **Tier 1 (Models & Enums — `app/models/`, `app/shared/enums.py`):**
   * **Phase 0.5–3:** **Không cần thay đổi** schema DB vì [`ChatStreamRun`](./backend/app/models/chat_stream_run.py), [`SACTask`](./backend/app/models/sac_task.py), [`Trace`](./backend/app/models/trace.py), [`Span`](./backend/app/models/span.py), [`SDKOperation`](./backend/app/models/sdk_operation.py), [`ChatMessage`](./backend/app/models/chat_message.py), [`UserLLMKey`](./backend/app/models/user_llm_key.py) đã đủ.
   * **Phase 4 (Tùy chọn nâng cao):** Nếu cần resume/audit từng sự kiện kiểu `deepseek-harness`, mới bổ sung bảng `agent_session_events` (Tier 1 + Alembic migration) theo thứ tự bottom-up.
2. **Tier 2 (Schemas & DTOs — `app/schemas/dto/`):** Giữ nguyên DTO hiện tại; chỉ thêm additive schema cho internal/SSE nếu mở rộng thinking stream.
3. **Tier 3 (Repositories — `app/repositories/`) & Tier 4 (`app/core/unit_of_work.py`):** Không đổi ở Phase 1–3; sửa bug dùng nhầm repo ngoài UoW trong `ChatStreamOutcomeHandler`. Chỉ thêm repo mới ở Phase 4 nếu thêm bảng ở Tier 1.
4. **Tier 5 (Services, Core, Guardrails, SDK, RAG):** ~90% thay đổi nằm ở đây (`app/services/llm/`, `app/services/agent/runtime/`, `app/services/chat/`, `app/guardrails/`, `app/sdk/`). Mọi service method mới bắt buộc gắn `@service_boundary(...)`, logger chuẩn module, audit log không lộ secret.
5. **Tier 6 (`app/api/controllers/chat.py`):** Giữ nguyên endpoint `/chat/stream` và `/chat/stream/{run_id}/cancel` (chỉ chỉnh tối thiểu nếu cần truyền cancel event trực tiếp hơn).
6. **Sidecar (`backend/runner/server.py`):** Bổ sung cơ chế kill subprocess khi request bị client/backend ngắt kết nối (ASGI receive disconnect monitor).
7. **Checkpointer (`app/graph/graphs/agent_graph.py`):** Phase 0 chuyển sang `MemorySaver` và gỡ `RedisSaver` + `langgraph-checkpoint-redis` khỏi dependency — không chờ đến Phase 4 như bản trước.

---

## 5. Lộ trình Thực hiện Từng Pha (Execution Phases)

> **Ghi chú điều chỉnh thứ tự (so với bản trước):**
> - Phase 0 gộp thêm 3 việc rẻ nhưng chặn rủi ro: bỏ `RedisSaver`, golden SSE test, thống nhất semantics fanout.
> - Thêm **Phase 0.5** để kéo việc async hóa hot path từ Phase 3 xuống. Lý do: sync DB đang chặn event loop *hôm nay*, và sửa trước khi port node giúp Phase 3 giảm từ ~6–10 ngày xuống ~4–6 ngày.
> - Phase 1 thu hẹp còn OpenAI-compatible; Anthropic/Gemini native adapters chuyển sang **Phase 1b** sau canary.
> - Phase 4 so parity theo *contract*, không so byte.

| Phase | Nội dung | Effort |
|---|---|---|
| 0 | Bug P0 + bỏ `RedisSaver` + golden SSE + fanout semantics | 3–5 ngày |
| 0.5 | Async hot path + batch embedding | 4–5 ngày |
| 1 | `LLMGateway` OpenAI-compatible + bỏ LiteLLM | 5–7 ngày |
| 1b | Native Anthropic/Gemini (sau canary) | 3–5 ngày |
| 2 | Cancellation + runner kill (+ telemetry 2b) | 4–6 ngày |
| 3 | Custom loop sau feature flag | 4–6 ngày |
| 4 | Parity + canary + cleanup | 3–5 ngày + 3–7 ngày chờ |

### Phase 0: Vá lỗi Production khẩn cấp, Khóa Baseline & Cắt phụ thuộc `RedisSaver` (3–5 ngày)
*Mục tiêu: Sửa các bug sống còn ngay trên luồng hiện tại, tạo lưới an toàn hồi quy (golden SSE test), thống nhất semantics fanout, và loại bỏ `RedisSaver` — tất cả trước khi thay đổi kiến trúc.*

1. **Sửa [`backend/app/services/chat/outcome.py`](./backend/app/services/chat/outcome.py#L169-L171):** Thay `self.stream_run_repo` bằng `uow.chat_stream_runs` trong `_update_outcome` để transaction `UnitOfWork(db)` cập nhật `ChatStreamRun`, `ChatMessage`, `SACTask` nguyên tử trên cùng 1 DB session.
2. **Sửa [`backend/app/services/chat/stream.py`](./backend/app/services/chat/stream.py#L1036-L1037) & [`outcome.py`](./backend/app/services/chat/outcome.py):**
   * Bắt `asyncio.CancelledError` trong `stream_events` để gọi `self.outcome.mark_disconnected(...)` (khi không phải `user_cancelled` đã mark trước đó) trước khi `raise`.
   * Gọi đủ `record_chat_stream_completed`, `record_chat_stream_failed`, `record_chat_stream_disconnected`, `record_sac_task_status` cho đường SaC.
   * Sửa dòng 1076 của `stream.py`: truyền `uuid.UUID(project_id)` thống nhất cho `DirectRAGFallbackService.stream_events`.
3. **Bỏ `RedisSaver`, chuyển sang `MemorySaver` (kéo từ Phase 4):**
   * Trong [`app/graph/graphs/agent_graph.py`](./backend/app/graph/graphs/agent_graph.py), bỏ nhánh `if settings.APP_ENV == "prod": RedisSaver(...)` và luôn dùng `MemorySaver`.
   * **Lý do:** `thread_id` đang được set bằng `sac_task_id or run_id` nên mỗi run là một thread riêng và **không có logic resume**. `RedisSaver` không mang lại giá trị nào nhưng bắt production phải có RedisJSON + RediSearch.
   * Gỡ `langgraph-checkpoint-redis` khỏi `requirements.txt` / `pyproject.toml` và image Docker; rà & xóa biến cấu hình chỉ phục vụ saver khỏi `settings.py` / `.env*`.
   * Giữ `langgraph` (chỉ `MemorySaver`) cho tới Phase 4.
   * **Kiểm chứng:** `tests/test_sac_api_stream.py` pass; `rg "langgraph.checkpoint.redis" backend/` không còn kết quả.
4. **Golden SSE contract test (mới):**
   * Thêm `tests/test_sse_contract_golden.py` dùng fixture input cố định + mock LLM/mock Qdrant (tái sử dụng fixture của `test_sac_api_stream.py`).
   * Assert **toàn bộ transcript event**: tập event type, thứ tự bắt buộc (`message.created` → … → `message.done`), payload tối thiểu từng event, invariant `message.delta` chỉ xuất hiện sau khi citation validator pass, và final content + citations.
   * Lưu snapshot JSON trong `tests/fixtures/sse/` làm reference cho Phase 4 và regression sau khi xóa LangGraph.
   * **Không** snapshot timestamp, `run_id`, token count tuyệt đối, hay thứ tự event không bắt buộc.
5. **Thống nhất semantics `fanout` giữa local SDK và runner (mới):**
   * Hiện [`sdk/low_level/retrieval.py`](./backend/app/sdk/low_level/retrieval.py#L415-L450) raise khi một variant lỗi (all-or-nothing), còn [`sdk/runner_client_sdk.py`](./backend/app/sdk/runner_client_sdk.py#L64-L71) nuốt lỗi và trả partial **trông như complete**.
   * Chốt semantics: **partial có đánh dấu**. Thêm `FanoutOutcome` gồm `hits`, `variant_status` (`completed` / `failed` / `timeout`), `degraded: bool`, `total_before_dedup`.
   * Ghi **một artifact tổng hợp** cho cả fanout với `status: completed|partial|failed` để [`evidence_io.load_turn_evidence`](./backend/app/graph/evidence_io.py) không reject oan cả turn khi chỉ 1 variant lỗi.
   * **Tương thích ngược:** giữ `sdk.fanout(...) -> List[SearchHit]` vì code do LLM sinh đang dùng; thêm `sdk.fanout_detailed(...) -> FanoutOutcome` cho nội bộ/validator. Artifact tổng hợp ghi `degraded` + `variant_status` để validator đọc mà không phụ thuộc return type.
   * `execution_validator` không được kết luận dựa trên fanout `degraded=True` nếu không có evidence bù.
6. **Chạy & lưu baseline test suite:**
   `pytest tests/test_agent_graph.py tests/test_react_nodes.py tests/test_sac_api_stream.py tests/test_stream_cancel.py tests/test_retry_backoff.py tests/test_byok.py tests/test_sandbox.py tests/test_langfuse.py tests/test_direct_rag_fallback.py tests/test_user_llm_keys.py tests/test_chat_session_llm_key.py tests/test_sse_contract_golden.py`

---

### Phase 0.5: Async hóa Hot Path — Hết Sync Blocking trên Event Loop (4–5 ngày)
*Mục tiêu: Kéo việc sửa sync blocking I/O từ Phase 3 xuống trước, để (a) production hết chặn event loop ngay từ tuần 2, và (b) khi port node sang native loop ở Phase 3, node chỉ còn là chuỗi `await` — giảm rủi ro và thời gian Phase 3.*

1. **Tạo helper `run_db_task()` (`app/services/agent/runtime/db.py`):**
   * `async def run_db_task(fn, *args, timeout_s=..., **kwargs)` chạy `fn` trong `asyncio.to_thread`, tự mở/đóng `SessionLocal()` riêng cho mỗi task (không share session giữa thread và event loop), có timeout + log khi chậm.
   * **Không** dùng lại `self.db` của request trong thread — tránh race condition và detached instance.
   * Thiết kế để sau này thay bằng `AsyncSession` mà không phải đổi call site.
2. **Sửa 6 call site nóng (đo trace trước/sau):**
   * `planner_node` — LTM recall ([`planner.py`](./backend/app/graph/nodes/planner.py#L137-L149)).
   * `executor_node` — SDKOperation count ([`executor.py`](./backend/app/graph/nodes/executor.py#L133-L147)).
   * `finalizer_node` — file/evidence query ([`finalizer.py`](./backend/app/graph/nodes/finalizer.py#L486-L537)).
   * `ChatStreamOutcomeHandler._update_outcome` ([`outcome.py`](./backend/app/services/chat/outcome.py#L153-L171)).
   * `budget_service` — `record_task_usage` / `record_platform_daily_usage`.
   * [`sdk/low_level/retrieval.py`](./backend/app/sdk/low_level/retrieval.py#L267-L312) — `log_sdk_operation`, `_retrieve_index_sync`, metadata lookup.
  2b. **Ngoài DB sync, còn phải đưa cả sync Qdrant & sync Redis vào thread** (chỉ bọc `SessionLocal()` là chưa đủ — các lời gọi HTTP sync này cũng chặn event loop y hệt):
    * [`app/services/agent/memory_service.py`](./backend/app/services/agent/memory_service.py): `qdrant_manager.search_vectors(...)` (sync HTTP, dòng ~105) và `db.scalars(...)` (dòng ~115, ~128) bên trong `async def`.
    * [`app/graph/nodes/finalizer.py`](./backend/app/graph/nodes/finalizer.py): `redis_cache_service.redis.setex(...)` (dòng ~486) và `evidence_service.validate_evidence_with_content(...)` (sync DB/Qdrant/file, dòng ~522) bên trong `async def`.
    * [`app/guardrails/router.py`](./backend/app/guardrails/router.py) (`check_query_relevance`): `EmbeddingManager.get_provider(async_mode=False).embed_text(...)`, `qdrant_manager.search_vectors(...)`, `SessionLocal()` — cả 3 đều sync trong `async def`.
    * Quy tắc: **mọi khối sync DB + sync Qdrant (HTTP) + sync Redis** trong async context đều phải đi qua `run_db_task()` / `asyncio.to_thread`, không chỉ riêng `SessionLocal()`.
3. **Budget check gộp theo step, không theo chunk:**
   * `record_task_usage` & `record_platform_daily_usage` chỉ chạy **một lần sau mỗi LLM step hoàn tất**, dùng usage chính xác; bỏ lời gọi trên mỗi `on_chat_model_end` trong [`stream.py`](./backend/app/services/chat/stream.py#L739-L751).
4. **Batch embedding & bound fanout:**
   * Thay N lần `embed_text` bằng 1 lần embed batch cho toàn bộ variants.
   * Thêm `timeout_s` per-variant, `limit_per_variant`, `top_k` sau dedup.
   * Đưa `concurrency` / `timeout` / `limit` vào [`settings.py`](./backend/app/config/settings.py) thay vì hardcode 12/32.
5. **`flush_sdk_operations_to_langfuse` không chặn:**
   * Chuyển sang `asyncio.create_task(...)` hoặc `asyncio.to_thread` fire-and-forget trong `finally`, có timeout ngắn để không treo shutdown.
6. **Đo & chứng minh:**
   * Thêm metric `db_task_wait_seconds` + `db_task_errors_total`; bật `asyncio` debug mode trong staging để phát hiện callback chậm.
   * Load test 10 stream song song: p95 time-to-first-delta **không** tăng tuyến tính theo số stream.

#### 6b. Nợ kỹ thuật còn lại của Phase 0.5 (đã ghi nhận sau review — xử lý ở Phase 1/2, KHÔNG chặn commit Phase 0.5)
1. **Mất accounting khi cancel đúng lúc đang ghi budget:** `record_task_usage` raise 429 khi `SACTask.status != RUNNING`, còn `mark_cancelled` / `mark_disconnected` set `CANCELLED` → write đang chạy nền có thể bị reject. Cần tách "ghi usage" (cho phép khi task `CANCELLED`/`COMPLETED`) khỏi "enforce budget" (chỉ khi `RUNNING`).
2. **Áp lực thread-pool:** `is_cancelled_async` chạy `to_thread` cho **mỗi** graph event, cộng mọi DB task → default executor (`min(32, cpu+4)`) dễ bão hòa. Xử lý ở Phase 1 bằng `redis.asyncio` + executor riêng có giới hạn.
3. **`run_db_task` timeout không dừng được DB work:** thread vẫn chạy và có thể commit **sau** khi timeout (đặc biệt budget write) → cần ghi rõ trong tài liệu vận hành và cân nhắc `statement_timeout` cho Postgres.
4. **Redis invalidation lịch sử chat giờ bị nuốt lỗi:** `preparer.py` chuyển `invalidate_history` ra caller, lỗi Redis chỉ log warning (trước đây fail request). Chấp nhận được, nhưng phải có metric cảnh báo cache stale.
5. **`memory_extractor` commit từng memory (N transaction)** thay vì 1 transaction cho N memory — cân nhắc gom lại batch insert.
6. **3 site sync còn lại trong `async def`** (đã xác minh là an toàn để hoãn): `app/rag/ingestion/handlers/embed_handler.py` (chạy trong Celery worker qua `asyncio.run`), `app/services/rag/document_chunk_embedding.py` (dead code, không có caller), `app/core/database.py:get_db` (FastAPI sync dependency → threadpool).

---

### Phase 1: `LLMGateway` OpenAI-Compatible & Thay Thế LiteLLM (5–7 ngày)
*Mục tiêu: Dẹp 4 đường gọi LLM phân mảnh và loại bỏ sự phụ thuộc vào LiteLLM Proxy bằng **một** native adapter OpenAI-compatible + Redis `KeyPool` + Fallback Router + connection pool + idle watchdog.*

> **Phạm vi Phase 1:** chỉ `openai_compat` (OpenAI, Azure, OpenRouter, DeepSeek, vLLM, Ollama) + `RedisKeyPool` + `retry` + `watchdog` + `client_pool` + `resolver`. BYOK Anthropic/Google tiếp tục dùng model LangChain chuẩn (`ChatAnthropic` / `ChatGoogleGenerativeAI`) do `llm_factory` tự build từ `resolve_llm_route()` + `RedisKeyPool` — **không viết custom `BaseChatModel` bọc gateway** (dễ lỗi vặt về callback/stream/usage metadata). Phase 1b sẽ thay bằng native adapter sau canary.

1. **Tạo module `app/services/llm/` mới:**
   * `types.py`: `LLMRouteConfig`, `PreparedLLMCall`, `LLMStreamChunk`, `LLMResult`, `LLMFailureCode`, `LLMError`.
   * `resolver.py`: một hàm duy nhất `resolve_llm_route(user_llm_config, legacy_api_keys, model_override)` chuẩn hoá precedence cho cả Chat, SaC, Guardrails, SDK, Ingestion (không đọc `LITELLM_PROXY_*`).
   * `key_pool.py`: `RedisKeyPool` (kế thừa logic 2-strike cooldown từ `DeepTutor/keypool.py`, đồng bộ `strikes`/`cooldown_until` qua Redis giữa `api` và Celery `worker`, fallback về `InMemoryKeyPool` khi Redis không sẵn sàng).
   * `client_pool.py`: event-loop-local LRU pool cho `AsyncOpenAI` / `AsyncAnthropic` / Google client (`maxsize=64`, `max_retries=0`, đóng an toàn khi evict hoặc shutdown FastAPI).
   * `adapters/`: **Phase 1 chỉ bắt buộc `openai_compat.py`** (OpenAI, Azure, OpenRouter, DeepSeek, vLLM, Ollama) chuẩn hoá streaming chunks, reasoning blocks, tool calls, và usage/cache tokens. `anthropic.py` và `gemini.py` chuyển sang **Phase 1b**; trong Phase 1, BYOK Anthropic/Google trên nhánh LangGraph tiếp tục dùng `ChatAnthropic` / `ChatGoogleGenerativeAI` qua `llm_factory.get_llm_client()` để không regress.
   * `watchdog.py`: async stream wrapper áp dụng `CHAT_PROVIDER_CHUNK_TIMEOUT_SECONDS` (idle per-chunk) và grace wait `1.0s` cho usage trailer sau `finish_reason`.
   * `retry.py`: error mapper chuẩn (`429`/`Retry-After`, `401/403`, `400/422`, `5xx`, `Timeout`, `EmptyResponse`) + step-boundary retry với exponential backoff + jitter + route fallback cho platform calls + `CancellationToken`.
   * `gateway.py`: class `LLMGateway` (gắn `@service_boundary`) cung cấp:
     * `prepare_call(...) -> PreparedLLMCall`
     * `stream(prepared, messages, ...) -> AsyncIterator[LLMStreamChunk]`
     * `complete(prepared, messages, ...) -> LLMResult`
     * `embed(texts, ...) -> list[list[float]]` (tái sử dụng `AsyncClientPool` & `RedisKeyPool`)
     * **Không có** `as_langchain_model()` / custom `BaseChatModel`. Nhánh LangGraph (Phase 1–2) để `llm_factory.get_llm_client()` tự khởi tạo `ChatOpenAI` / `ChatAnthropic` / `ChatGoogleGenerativeAI` chuẩn dùng `resolve_llm_route()` + `RedisKeyPool` (precedence thống nhất, key rotation, `max_retries=0`).
2. **Di chuyển toàn bộ caller sang `LLMGateway` & cắt bỏ tham chiếu LiteLLM trong code:**
   * [`app/core/llm_factory.py`](./backend/app/core/llm_factory.py) → build model LangChain chuẩn từ `resolve_llm_route()` + `RedisKeyPool` của gateway (phục vụ nhánh `agent_graph.astream_events` ở Phase 1–2; không custom wrapper).
   * [`app/api/controllers/internal_sdk.py`](./backend/app/api/controllers/internal_sdk.py) → các đường `/llm/query`, `/llm/extract-many`, và dịch query trong `/retrieve` (`get_llm_client` ở dòng ~246) + `EmbeddingManager` (dòng ~229, 233) phải đi qua gateway/resolver — **không được sót đường gọi cũ**.
   * [`app/services/chat/providers.py`](./backend/app/services/chat/providers.py) (`OpenAIChatCompletionProvider`) → delegate sang `LLMGateway.stream`.
   * [`app/sdk/high_level/llm.py`](./backend/app/sdk/high_level/llm.py) (`LLMSDK`) → dùng `LLMGateway.complete` (có retry, không nuốt exception mù quáng, trả structured error rõ ràng; đảm bảo dev `local` mode không lộ key hệ thống ra env của user code).
   * [`app/guardrails/router.py`](./backend/app/guardrails/router.py) → dùng `LLMGateway.complete`.
   * [`app/rag/ingestion/handlers/summary_handler.py`](./backend/app/rag/ingestion/handlers/summary_handler.py#L49-L68) → bỏ điều kiện check cứng `settings.LITELLM_PROXY_KEY`, gọi qua `LLMGateway`.
   * [`app/rag/embeddings/providers/async_openai_provider.py`](./backend/app/rag/embeddings/providers/async_openai_provider.py) & [`openai_provider.py`](./backend/app/rag/embeddings/providers/openai_provider.py) → bỏ nhánh `LITELLM_PROXY_URL`/`LITELLM_PROXY_KEY`, dùng cấu hình + pool/key rotation của `LLMGateway`.
   * [`app/config/settings.py`](./backend/app/config/settings.py): thêm `PLATFORM_API_KEYS` (hỗ trợ danh sách nhiều key), `PLATFORM_FALLBACK_ROUTES`, `LLM_CLIENT_POOL_MAXSIZE`; đánh dấu deprecated `LITELLM_PROXY_URL`/`LITELLM_PROXY_KEY`.
   * [`backend/pyproject.toml`](./backend/pyproject.toml): khai báo **trực tiếp** các package hiện đang ăn theo transitive của `openai`/`langchain-*` nhưng sẽ cần khi bỏ LangChain hoặc dùng ở Phase 2: `httpx`, `anthropic`, `google-genai`. Không chờ tới Phase 4 mới phát hiện thiếu.
3. **Unit tests cho Phase 1:**
   * Test precedence BYOK vs Platform Routes nhất quán ở mọi caller (kể cả fallback Anthropic/Google qua LangChain bridge).
   * Test `RedisKeyPool` xoay vòng key, mark 429 strike đồng bộ qua Redis, và fallback về in-memory khi Redis tắt.
   * Test OpenAI-compatible adapter, LRU pool eviction + `aclose()`, idle watchdog ngắt stream treo, retry 429 tôn trọng `Retry-After`, và route fallback khi provider chính lỗi.
4. **Phase 1b (sau canary, không chặn Phase 2–4):**
   * Native `AnthropicAdapter` + `GeminiAdapter` trên `LLMGateway` (cho `providers.py`, `LLMSDK`, `internal_sdk.py`, `guardrails/router.py`, `summary_handler.py` và chuẩn bị cho `native` loop ở Phase 3). Nhánh LangGraph (Phase 1–2) vẫn giữ `ChatAnthropic` / `ChatGoogleGenerativeAI` chuẩn trong `llm_factory` cho tới khi gỡ LangGraph ở Phase 4.
   * Test capability projection khi đổi BYOK giữa các turn trong cùng `ChatSession` (OpenAI → Anthropic → Google).

---

### Phase 2: Cooperative Cancellation & Async Sandbox Runner (+ Telemetry 2b) (4–6 ngày)
*Mục tiêu: Đảm bảo bấm Stop/Disconnect là dừng ngay cả LLM lẫn sandbox, và thống nhất observability. Sync blocking đã được xử lý ở Phase 0.5.*

1. **Nâng cấp `SandboxExecutor` ([`app/guardrails/sandbox.py`](./backend/app/guardrails/sandbox.py)) & [`backend/runner/server.py`](./backend/runner/server.py):**
   * Thay `urllib.request.urlopen` trong `asyncio.to_thread` bằng `httpx.AsyncClient` (dùng chung connection pool), truyền `cancel_event` / `asyncio.Task` cancellation.
   * Trong `backend/runner/server.py`: thêm watcher `await request.is_disconnected()` song song với `proc.communicate()` (qua `asyncio.wait(..., return_when=FIRST_COMPLETED)`); nếu client đóng HTTP connection do backend abort → `proc.kill()`, `await proc.wait()` ngay lập tức, giải phóng CPU/RAM sidecar và cho phép backend `SandboxSlotLimiter.release()` ngay.
      * ⚠️ **Cơ chế kill phải dọn cả process con:** `request.is_disconnected()` có thể trễ nếu proxy/keep-alive không chuyển TCP close ngay. Khi spawn subprocess dùng `start_new_session=True` rồi hủy bằng `os.killpg(os.getpgid(proc.pid), signal.SIGTERM/SIGKILL)` kèm `except ProcessLookupError`, để dọn sạch mọi process con của code user chạy trong sandbox. Sau đó mới `await proc.wait()`.
      * ⚠️ Thêm endpoint **`POST /cancel/{task_id}`** trên runner làm đường hủy tường minh dự phòng cho trường hợp TCP disconnect không tới kịp — backend gọi endpoint này khi `CancellationController` báo hủy nhưng HTTP connection tới runner vẫn còn.
2. **Tạo `CancellationController` (`app/services/agent/runtime/cancellation.py`):**
   * Hợp nhất `is_disconnected()`, `RedisStreamStateManager.is_cancelled(run_id)` (thêm Redis Pub/Sub hoặc polling async không chặn loop), `CHAT_STREAM_TOTAL_TIMEOUT_SECONDS`, và budget exceeded signal.
3. **Chuẩn hoá `TelemetryRecorder` (`app/services/agent/runtime/telemetry.py`) — Phase 2b:**
   * Có thể chạy song song hoặc ngay sau 2.1–2.2; **không chặn Phase 3** (Phase 3 dùng interface `TelemetryRecorder` với implementation tạm nếu chưa xong).
   * Tạo `Trace` record cho mỗi SaC run và ghi `Span` bất đồng bộ (qua `asyncio.to_thread`, không chặn loop) cho từng step (`planner`, `reasoner`, `sandbox`, `execution_validator`, `finalizer`, `citation_validator`, `memory_extractor`).
   * Chuyển `Langfuse` sang client explicit (không mutate `os.environ`) + đẩy span không chặn luồng chính; giữ nguyên `redact_sensitive_data` và `truncate_source_snippets` như [`langfuse_tracing.py`](./backend/app/core/langfuse_tracing.py#L107-L113).
   * Tích hợp `trace_task_span` (OpenTelemetry) và `ChatStageTimings` vào cùng một điểm hook.

---

### Phase 3: Agent Loop Thuần Python Thay Thế LangGraph (4–6 ngày, sau khi Phase 0.5 đã async hóa node)
*Mục tiêu: Xây dựng `AgentLoopRunner` + `SearchAsCodeHost` + `StreamBus` chạy song song sau feature flag `AGENT_RUNTIME_ENGINE`. Nhờ Phase 0.5, node đã là chuỗi `await` nên phần port chủ yếu là cơ học.*

1. **Xây dựng core runtime (`app/services/agent/runtime/`):**
   * `state.py`: `AgentRunState`, `TurnRecord`, `TurnSummary`, `StepResult` (pure dataclasses/Pydantic, không phụ thuộc `langchain_core.messages.add_messages`).
   * `stream_bus.py`: `StreamBus` + `AgentEvent` (tham khảo `DeepTutor/stream_bus.py` — `asyncio.Queue` theo loop, gán `seq`, `mark_closed()` an toàn). Replay ở đây là **in-process** (nhiều consumer trong cùng run); replay sau khi SSE reconnect cần lưu event bền vững, xem mục 4 (`agent_session_events`) — **không** nằm trong Phase 3.
   * `loop.py`: `AgentLoopRunner` + `AgentHost` protocol (tham khảo `DeepTutor/loop.py` kết hợp `deepseek-harness/agent.ts`):
     * Vòng ngoài `SearchLoop` (`for turn in range(max_turns)`):
       1. Check `cancellation.throw_if_cancelled()` + kiểm tra total deadline.
       2. `ReasonerStep`: gọi `LLMGateway` (cấu hình frozen). Nếu gặp `LLMError`:
          * Ở Turn 1 chưa có evidence → raise `RecoverableAgentError` (nếu error code retryable/fallbackable) hoặc `TerminalAgentError`.
          * Ở Turn > 1 đã có `selected_evidence` hợp lệ của chính run đó → ghi nhận degradation và chuyển sang `FinalizerStep`.
       3. `SandboxStep` + `ExecutionValidatorStep`: chạy AST validate → `SandboxExecutor.execute(..., cancel_event=...)` → load trusted artifact từ `evidence_dir` → đọc `completion_signal.json` → tính `stagnation_counter`, `low_retrieval_counter`, `artifact_recovery_*`.
       4. `ObserverStep`: kiểm tra target met (`coverage >= 0.90 and confidence >= 0.80`), 3 lỗi sandbox liên tiếp, stagnation >= 3, hoặc `current_turn >= max_turns`.
     * Vòng trong `SynthesisLoop` (`for attempt in range(2)`):
       1. `FinalizerStep`: validate evidence ownership & source digest, kiểm tra hard refusal (⚠️ KHÔNG đánh số lại `[1..N]` — xem lưu ý ngay dưới), stream draft vào `AttemptBuffer`, áp dụng `_append_grounded_scope_repairs`.
      * ⚠️ **Invariant đánh số citation (bắt buộc khi port):** `evidence_index` do `CitationEvidenceService` gán theo **vị trí gốc** trong danh sách evidence. Nếu finalizer renumber `[1..N]` liên tục sau khi có item invalid nằm trước thì marker `[k]` trong prompt sẽ lệch với `evidence_index` trong record (xem comment chặn ở `finalizer.py`: "Preserve the service-assigned evidence indexes…"). Native loop phải **giữ nguyên index gốc, kể cả khi có gap** (vd `[1]`, `[5]`). Đã có test bảo chứng (`...keeps_original_evidence_index...`, `...ignores_non_dict_items...` ở `tests/test_phase7_citations.py`).
      * ⚠️ **Invariant hậu xử lý sau graph (bắt buộc khi port):** 2 bước đang chạy trong `stream.py` sau khi graph kết thúc phải được tái tạo đúng trong native loop, không được "dọn" lúc port: (a) `sac_answer_repair` qua `_append_grounded_scope_repairs` (~dòng 850); (b) chặn citation mồ côi (~dòng 978–985).
       2. `CitationValidatorStep`: kiểm tra missing subparts/facets, physical & semantic entailment. Nếu pass → commit `validated_final_answer` và emit `message.delta`; nếu fail lần 1 → phản hồi `unverified_claims` để `FinalizerStep` viết lại; nếu fail lần 2 → lọc câu chưa xác minh giữ partial grounded answer hoặc từ chối an toàn (giữ nguyên 100% logic hiện tại của `citation_validator.py`).
     * `MemoryExtractionStep`: chạy hậu xử lý trích xuất LTM (bọc `try/except`, timeout ngắn, không làm fail câu trả lời chính).
   * `sse_adapter.py`: chuyển `AgentEvent` từ `StreamBus` sang đúng payload SSE của [`SACGraphStreamer`](./backend/app/services/chat/sac_graph_streamer.py) (`message.created`, `agent.plan`, `agent.code`, `agent.executing`, `agent.sandbox_output`, `agent.debugging`, `agent.thinking`, `agent.validating_citations`, `agent.retrieval`, `message.delta`, `message.done`, `error`).
2. **Tái cấu trúc module logic từ `app/graph/nodes/` thành pure step services:**
   * Tách các hàm thuần nghiệp vụ (`build_working_memory`, `_extract_code_block`, `_should_normalize_multifaceted_retrieval`, `_build_safe_retrieval_recovery_code`, `_same_script`, `validate_evidence`, `_semantically_unsupported_markers`, `_remove_unverified_sentences`, `_append_grounded_scope_repairs`, v.v.) vào `app/services/agent/steps/` để dùng chung hoặc thay thế dần node LangGraph mà không làm gãy logic domain tinh chỉnh lâu nay.
3. **Tích hợp Feature Flag vào `ChatStreamService`:**
   * Thêm setting `AGENT_RUNTIME_ENGINE: Literal["langgraph", "native"] = "langgraph"` trong `Settings`.
   * Trong `ChatStreamService.stream_events`:
     * `"langgraph"` → luồng cũ (đã vá Phase 0).
     * `"native"` → chạy `AgentLoopRunner` + `StreamBus` + `SACEventAdapter`.
4. **Không làm lại việc đã xong:** I/O async đã xử lý ở Phase 0.5, observability đã có ở Phase 2b. Phase 3 chỉ gắn `TelemetryRecorder` vào từng step của `AgentLoopRunner`, không thêm logic DB/HTTP mới.

---

### Phase 4: Kiểm thử Parity, Canary Production & Gỡ bỏ LangGraph (3–5 ngày + thời gian theo dõi)
*Mục tiêu: Chứng minh runtime mới tương đương hoặc vượt trội runtime cũ trên mọi kịch bản lỗi trước khi gỡ hẳn LangGraph.*

1. **Parity & Chaos Test Suite (bắt buộc PASS 100%):**
   * **Functional Parity (theo contract, không so byte):** cùng fixture input/mock LLM/mock Qdrant, so sánh:
     * **Event contract:** cùng tập event type, cùng thứ tự bắt buộc (`message.created` → … → `message.done`), cùng invariant "`message.delta` chỉ xuất hiện sau khi citation validator pass".
     * **Nội dung:** cùng final content (chuẩn hóa whitespace), cùng `validated_evidence`, cùng `citations`, cùng DB state (`ChatStreamRun`, `ChatMessage`, `SACTask`, `SDKOperation`).
     * **Không so:** timestamp, `run_id`, token usage tuyệt đối, timing, và thứ tự event không bắt buộc.
     * **Reference:** golden snapshot ở Phase 0 (`tests/fixtures/sse/`) — dùng làm chuẩn hồi quy sau khi LangGraph bị xóa.
   * **Chaos / Resilience Tests (mô phỏng sự cố thật):**
     * LLM treo giữa stream (không trả chunk sau 20s) → idle watchdog cắt và fallback/retry đúng.
     * LLM trả 429 kèm `Retry-After` ở Turn 1 → retry có jitter, nếu hết budget thì fallback sang `DirectRAGFallbackService` chứ **không** ra proactive refusal sai.
     * User bấm Cancel hoặc đóng tab SSE khi sandbox đang `sleep(30)` → runner kill subprocess trong < 1s, `SandboxSlotLimiter` nhả slot, DB ghi `DISCONNECTED` / `CANCELLED` và audit `chat.cancel`.
     * Vượt `max_tokens_per_task` / `daily_platform_cost_usd` ở Finalizer hoặc Citation retry → ngắt ngay trước khi stream tiếp, trả `code: "budget_exceeded"`.
     * Đổi BYOK key (OpenAI → Anthropic → Google) giữa các turn trong cùng `ChatSession` → lịch sử không lỗi format.
2. **Rollout Production theo từng nấc:**
   * Dev/Staging bật `AGENT_RUNTIME_ENGINE=native` mặc định, chạy full integration + load test (nhiều user stream song song).
   * Production canary (theo env hoặc tỷ lệ user/flag), theo dõi dashboard Prometheus (`chat_streams_total`, `chat_stream_duration_seconds`, `chat_stream_time_to_first_delta_seconds`, `chat_pipeline_stage_duration_seconds`, `sac_telemetry_errors_total`) và Langfuse/Span DB trong 3–7 ngày.
3. **Cleanup & Decommission (Gỡ bỏ hoàn toàn LiteLLM & LangGraph):**
   * **Gỡ LiteLLM khỏi Docker & Config:** xóa service `litellm` và `depends_on: litellm` trên `api`/`worker` trong [`backend/docker/docker-compose.yml`](./backend/docker/docker-compose.yml) và [`backend/docker/docker-compose.production.yml`](./backend/docker/docker-compose.production.yml); xóa [`backend/docker/litellm-config.yaml`](./backend/docker/litellm-config.yaml); gỡ bỏ `LITELLM_PROXY_URL` / `LITELLM_PROXY_KEY` khỏi [`settings.py`](./backend/app/config/settings.py) và `.env*`.
   * **Gỡ LangGraph:** khi native runtime ổn định qua canary, đặt mặc định `native`, xóa `agent_graph.py`, `graph_builder.py`, bỏ phụ thuộc `langgraph` và `langfuse.langchain` khỏi `requirements.txt` / `pyproject.toml`. (`RedisSaver` + `langgraph-checkpoint-redis` đã được gỡ từ Phase 0, không chờ đến bước này.)
4. **Mở rộng tùy chọn hậu-refactor (Tier 1–4 Bottom-Up):**
   * Chỉ khi cần tính năng *pause/resume nhiều bước*, *audit event chi tiết theo seq*, hoặc *steer (gửi thêm chỉ thị giữa lúc agent đang chạy)*: bổ sung bảng `agent_session_events` (Tier 1 + Alembic) → DTO (Tier 2) → Repo (Tier 3) → `UnitOfWork` (Tier 4) → `AgentRunner` projection (Tier 5), học theo mô hình `Session` của `deepseek-harness`.

---

## 6. Tiêu chí Nghiệm thu Production (Definition of Done)

- [ ] **0 phụ thuộc LiteLLM:** service `litellm`, `litellm-config.yaml` và `LITELLM_PROXY_*` được gỡ sạch; mọi đường chat, SaC, guardrails, ingestion (`summary_handler`), `internal_sdk`, embeddings chạy trực tiếp qua `LLMGateway` + Native Adapters + `RedisKeyPool` (với `sandbox-runner` vẫn cô lập hoàn toàn trên `sandbox-internal`).
- [ ] **0 điểm gọi LLM ngoài `LLMGateway`:** mọi đường gọi dùng chung credential precedence, client pool, idle watchdog, route fallback và error taxonomy.
- [ ] **0 phụ thuộc `RedisSaver`:** `agent_graph.py` chỉ dùng `MemorySaver`; `langgraph-checkpoint-redis` và yêu cầu RedisJSON/RediSearch bị gỡ khỏi dependency (Phase 0).
- [ ] **Golden SSE contract test:** `tests/test_sse_contract_golden.py` PASS cho cả `langgraph` và `native`, snapshot nằm trong `tests/fixtures/sse/`.
- [ ] **Fanout partial có đánh dấu:** `FanoutOutcome.degraded` được set đúng ở cả local SDK và runner; `execution_validator` không kết luận dựa trên fanout `degraded=True` nếu thiếu evidence bù.
- [ ] **0 sync DB/HTTP/Redis blocking call** chạy trực tiếp trên event loop trong hot-path stream.
- [ ] **0 orphan `STREAMING` / `RUNNING` run** khi client disconnect, cancel phân tán, timeout, hoặc exception.
- [ ] **Sandbox abort < 1s:** hủy stream trong lúc sandbox đang chạy sẽ kill subprocess ở `runner` và giải phóng slot ngay.
- [ ] **Phân tách lỗi LLM & thiếu bằng chứng:** lỗi 429/timeout/5xx của provider không bị ngụy trang thành câu từ chối thiếu tài liệu.
- [ ] **Đủ 4 kênh Observability:** Prometheus metrics (kể cả SaC stream outcomes), OpenTelemetry spans, DB `Trace`/`Span`, và Langfuse (không mutate `os.environ`).
- [ ] **100% test cũ + golden SSE + test parity + test chaos PASS** và chạy ổn định qua canary trước khi gỡ `LangGraph`.
