# Kế Hoạch Nâng Cấp Hệ Thống Memory cho RAGFlash (Hậu Agent Loop Refactor)

> Tài liệu kế hoạch kỹ thuật để nâng cấp **Working Memory** và **Long-Term Memory (LTM)** cho RAGFlash sau khi hoàn tất [`AGENT_LOOP_PROD_REFACTOR_PLAN.md`](./AGENT_LOOP_PROD_REFACTOR_PLAN.md).
>
> **Trạng thái triển khai (2026-12-14): ✅ M0–M3 (backend) đã triển khai xong** — migration `9c4e7a1b2d3f`, 68 test memory + test kề cận pass. Còn lại trước khi lên production thật: chạy script backfill payload Qdrant + chạy Celery worker/beat + test `read-spill` end-to-end qua runner sidecar (môi trường dev hiện tại không có các thành phần này); frontend Memory Viewer (M3 tùy chọn) chưa làm. Compactor dùng nén deterministic thay vì LLM-summary (lý do ghi trong docstring `ContextCompactor` ở `preparer.py`).
>
> **Nguồn tham chiếu kiến trúc đã đối chiếu trực tiếp trong workspace:**
> - **RAGFlash (`backend/`, `PROJECT_ARCHITECTURE.md`):** kiến trúc 6 tầng (Tier 1–6), `UserMemory` + `QDRANT_COLLECTION_MEMORIES`, `MemoryService`, `build_working_memory`, và runtime đích `LLMGateway` + `AgentLoopRunner` (`SearchAsCodeHost`).
> - **DeepTutor (`DeepTutor/deeptutor/services/memory/`):** mô hình LTM 3 tầng (`L1 trace/snapshot` → `L2 per-surface` → `L3 profile/preferences`), `recall.py` (stamps-only + tính sẵn `days_ago`), và `consolidator` + `ops` (`add / edit / delete`).
> - **deepseek-harness (`deepseek-harness/packages/`):** `spill` / `spill-policy` (offload output lớn), `compaction` / `compaction-tool-result-pruner` (cắt tỉa/nén context giữ toàn vẹn cặp call/result), và dynamic system prompt assembly.

---

## 1. Điều kiện Tiên quyết & Mục tiêu

### 1.1. Điều kiện tiên quyết (từ `AGENT_LOOP_PROD_REFACTOR_PLAN.md`) — ✅ ĐÃ THỎA MÃN
Kế hoạch này chỉ bắt đầu **sau khi** các thành phần sau đã ổn định ở `AGENT_RUNTIME_ENGINE=native`. **Trạng thái rà soát thực tế (2026-12-14): cả 3 đều đã xong, không còn là việc tương lai:**
1. **`LLMGateway`** (`app/services/llm/gateway.py`) đã thay thế LiteLLM, cung cấp `complete()` / `embed()` chuẩn cho cả API và Celery worker. → Mọi embedding của memory ở Phase M1+ **bắt buộc** đi qua `LLMGateway.embed()` (đúng BYOK/platform route), không dùng trực tiếp `app.sdk.low_level.processing.embed` như `MemoryService` hiện tại.
2. **`AgentLoopRunner` + host** (`app/services/agent/runtime/loop.py`, `NodeHost`/`SearchAsCodeHost`) đã tách các bước thành pure step services (`PlanPhase`, `ReasonerStep`, `SandboxStep`, `FinalizerStep`, `MemoryExtractionStep`). Native là engine duy nhất: `settings.py` ghi rõ từ Phase 4 giá trị khác `native` bị bỏ qua (chỉ còn giá trị cho rollback bằng cách revert commit).
3. **`run_db_task()`** (`app/services/agent/runtime/db.py`) đã đảm bảo không có sync DB / Qdrant / Redis blocking trên event loop; `MemoryService`/`planner_node` hiện tại đã dùng `run_db_task` + `asyncio.to_thread`.

### 1.2. Các điểm yếu cần giải quyết của Memory hiện tại
1. **LTM chỉ thêm (`append-only`), không sửa/xóa:** `memory_extractor_node` hiện tại luôn gọi `MemoryService.save_memory(...)` tạo bản ghi mới, dẫn đến trùng lặp và mâu thuẫn khi user đổi cấu hình hoặc thói quen.
2. **Thiếu phân tầng & thiếu phạm vi Project:** `UserMemory` hiện tại chỉ lưu phẳng theo `user_id` (global), chưa tách rõ **L1 (hoạt động gần đây có `days_ago`)**, **L2 (ngữ cảnh theo `project_id`)**, và **L3 (hồ sơ/sở thích xuyên suốt)**.
3. **Working Memory chưa có Spill & Compaction:** `build_working_memory` chưa có cơ chế offload output lớn hoặc nén `conversation_history` / `turn_summaries` khi phiên hỏi đáp kéo dài.

---

## 2. Kiến trúc Memory Đích (2 Trụ cột)

```
┌──────────────────────────────────────────────────────────────────────────────┐
│ TRỤ CỘT A: WORKING MEMORY & CONTEXT ENGINEERING (Học từ deepseek-harness)   │
│  • SpillStore: Offload sandbox stdout / retrieval hits lớn ra file/Redis     │
│  • ContextCompactor: Nén conversation_history + tỉa turn_summaries cũ       │
│  • DynamicPromptAssembler: Cấp token budget riêng cho L1 / L2 / L3 / History │
└──────────────────────────────────────────────────────────────────────────────┘
                                       │
                                       ▼ (Hậu xử lý non-blocking qua Celery)
┌──────────────────────────────────────────────────────────────────────────────┐
│ TRỤ CỘT B: LONG-TERM MEMORY 3 TẦNG (Học từ DeepTutor, lưu Postgres + Qdrant) │
│  • L1 (Recent Stamps): Sự kiện gần đây (label <= 200 chars + days_ago)       │
│  • L2 (Project Scope): Kiến thức/quy ước gắn với project_id                  │
│  • L3 (Global Profile): Fact & Preference bền vững theo user_id              │
│  • MemoryConsolidator: Đối chiếu top-K cũ → xuất ops (ADD / UPDATE / DELETE) │
└──────────────────────────────────────────────────────────────────────────────┘
```

### Trụ cột A: Working Memory (học từ `deepseek-harness`)
1. **Spill Store (`app/services/agent/runtime/spill.py`):**
   - Khi stdout từ `SandboxStep` hoặc payload trung gian vượt ngưỡng cấu hình, tự động ghi toàn bộ ra `state_dir/spill/<turn>_<id>.txt` (tên file sanitize, một segment an toàn — không nhận path thô từ model) và chỉ đưa **locator opaque + head/tail + số byte/token đã cắt** vào `working_memory`/`observation`. Ngưỡng đo bằng token qua `count_tokens()` sẵn có (`app/core/utils.py`, tiktoken `cl100k_base` fallback), tính cả phần wrapper/notice; cấu hình qua settings mới `MEMORY_SPILL_THRESHOLD_TOKENS` (mặc định ~1.000 token ≈ tương đương trần stdout 3.000 chars hiện tại ở `executor.py`), `MEMORY_SPILL_MAX_BYTES_PER_RUN`.
   - ⚠️ **Cơ chế đọc lại (điểm plan bản đầu thiếu):** sandbox **chặn `open()`/`Path.read_text()`** bằng AST validator (`app/guardrails/sandbox.py`) và `reasoning.py` còn có recovery rule cấm việc này — model-written code **không thể** tự đọc file spill. Do đó phải thêm primitive host-side mới `sdk.read_spill(locator, offset_chars=0, limit_chars=...)`, triển khai ở **cả hai** đường SDK (local `app/sdk/low_level/` và runner `app/sdk/runner_client_sdk.py` + `internal_sdk`), có bounds theo byte/char và chỉ cho phép locator thuộc đúng run hiện tại. Token budget của phần đọc trả về cũng phải bị chặn trần.
   - **Vòng đời:** `state_dir` hiện bị `shutil.rmtree` xóa ở cuối run (`app/services/chat/stream.py`) → spill chỉ sống **trong 1 run, nhiều turn**. Locator hết hiệu lực khi run kết thúc; nếu cần giữ qua run thì phải chuyển sang object storage/Redis (ngoài phạm vi M0, ghi rõ là giới hạn đã biết). Xóa thư mục spill cùng cơ chế cleanup hiện tại, không để sót file.
2. **Context Compactor & Windowing — 2 tầng, không chỉ `working_memory`:**
   - **Tầng trong run** (`build_working_memory` hiện nằm ở `app/services/agent/steps/reasoning.py`, không phải file `working_memory.py`): áp token budget cho từng section (history / turn_summaries / constraints / files). Với `turn_summaries`: giữ chi tiết 3 turn gần nhất, turn cũ hơn chỉ giữ 1 dòng outcome cốt lõi (bảo toàn `selected_evidence_turn`, `last_failed_code`).
   - **Tầng qua run** (`ChatStreamPreparer.build_conversation_context` ở `app/services/chat/preparer.py`): đây mới là nơi cắt `conversation_history` thật (`CHAT_HISTORY_MAX_CHARS=50_000`, `CHAT_HISTORY_LIMIT=30`, hiện **cắt bỏ** message cũ nhất khi vượt trần). Compactor phải thay cơ chế cắt-bỏ này bằng tóm tắt phần cũ, và **bắt buộc giữ lại `citation_evidence` đã validate** của assistant messages cũ (finalizer cần để revalidate khi user follow-up kiểu dịch/viết lại câu trả lời trước). Summary do LLM tạo một lần cho phần history cũ, cache theo `session_id + phạm vi message` (không gọi LLM mỗi turn), mọi thao tác sync đi qua `run_db_task`; lỗi summary → fallback về cắt-bỏ như hiện tại + log warning, không fail request.
   - Trần áp dụng trên **toàn bộ giá trị emit** (gồm header/notice), cấu hình qua settings `WORKING_MEMORY_MAX_TOKENS`, `HISTORY_SUMMARY_TRIGGER_TOKENS`.
3. **Dynamic System Prompt Sectioning:**
   - Render `L1 Recent (kèm days_ago)`, `L2 Project Memory`, `L3 User Profile` thành các block tách biệt có giới hạn token cứng (`MEMORY_L1_MAX_TOKENS`, `MEMORY_L2_MAX_TOKENS`, `MEMORY_L3_MAX_TOKENS`) ở `PlanPhase` / `ReasonerStep`, **không** append vĩnh viễn vào `conversation_history` trong DB.

### Trụ cột B: Long-Term Memory 3 Tầng (học từ `DeepTutor`)
> **Điều chỉnh kiến trúc cho phù hợp `RAGFlash`:** Thay vì lưu file Markdown/JSONL trên disk như DeepTutor (chỉ hợp single-node), toàn bộ L1/L2/L3 được lưu trên **PostgreSQL + Qdrant** để hỗ trợ multi-tenant và worker phân tán.

1. **L1 — Recent Activity Stamps (không đọc body, có `days_ago`):**
   - Ghi nhận các hoạt động gần đây của user với **đúng 3 surface** (`MemorySurface` enum ở Tier 1): `chat` (user đặt câu hỏi — gồm cả SaC run, vì SaC chạy trong chat stream nên **không** stamp `SACTask` riêng nữa để tránh trùng), `document` (document đạt trạng thái READY), `preference` (user cập nhật explicit preferences thành công). Mỗi stamp chỉ gồm `surface`, `project_id` (preference để `NULL` vì là global), `label` (<= 200 ký tự, đã sanitize), và `created_at`. Không thêm surface `api_key`/`llm_key`/`project` ở M2: nhạy cảm bảo mật hoặc tín hiệu quá thấp so với nhiễu.
   - Khi recall trong `PlanPhase`, Python tính sẵn **`days_ago: int`** (giống `DeepTutor/deeptutor/services/memory/recall.py`) để LLM biết ngay ngữ cảnh mới hay cũ mà không phải tự tính toán trên ISO timestamp.
2. **L2 — Project-Scoped Memory (`project_id != NULL`):**
   - Lưu các fact/quy ước đặc thù của một repo/project (ví dụ: `"Project này dùng FastAPI 6-tier, port 8000, auth qua JWT cookie"`).
   - Khi recall cho một câu hỏi thuộc `project_id = X`, ưu tiên truy xuất L2 của `X` trước, không bị nhiễu bởi quy ước của project `Y`.
3. **L3 — Global User Profile & Preferences (`project_id IS NULL`):**
   - Lưu sở thích/thói quen xuyên suốt của user (`MemoryType.PREFERENCE`, `MemoryType.FACT` toàn cục), ví dụ: `"User thích trả lời ngắn gọn kèm file link, ưu tiên Python stdlib"`.
   - ⚠️ **Quan hệ với `UserPreference` sẵn có (bản đầu bỏ sót):** bảng `user_preferences` (JSONB 1-1, user tự đặt qua settings API) là **explicit memory — nguồn sự thật cao nhất**. Consolidator **không bao giờ ghi đè** explicit preferences (học DeepTutor: `preferences` không auto-consolidated); khi recall, explicit preferences được inject trước/trên L3 tự suy luận, và nếu mâu thuẫn thì explicit thắng.
4. **Memory Consolidator (`ADD / UPDATE / DELETE` thay vì `append-only`):**
   - `MemoryExtractionStep` sau mỗi run đẩy job nhẹ sang Celery task (`consolidate_user_memory_task`). Task **idempotent**: job mang `source_task_id`, retry của Celery không được tạo memory trùng (xem `content_hash` ở Tier 1).
   - Task gọi `MemoryService.recall_candidates(user_id, project_id, query, k=10)` lấy top-K memory liên quan hiện có (kèm `id` + `content` + `layer` + `memory_type`, **chỉ trong đúng `user_id` và (project khớp hoặc global)**), gửi cùng **directive gốc + `turn_summaries`** (directive chứa phát biểu trực tiếp của user — chỉ `turn_summaries` là không đủ) vào `LLMGateway.complete()` với JSON schema bắt buộc trả về danh sách operations:
     - `{"op": "add", "layer": "l2_project|l3_global", "memory_type": "fact|preference|summary", "content": "..."}` — prompt phải có tiêu chí chốt L2 vs L3 (fact gắn repo/port/framework của project → L2; thói quen xuyên suốt → L3) và **phân loại `memory_type` thật** (extractor hiện tại hardcoded `FACT` — phải bỏ).
     - `{"op": "update", "target_id": "<uuid>", "content": "..."}`
     - `{"op": "delete", "target_id": "<uuid>", "reason": "contradicted|superseded|stale|low-signal"}` (enum đóng như DeepTutor `ops.py`).
   - **Validate batch trước khi áp (bắt buộc, học `DeepTutor/services/memory/ops.py`):** toàn bộ ops được validate như một transaction — `content` 1..500 ký tự (fact ngắn gọn, không lưu cả đoạn văn), `target_id` phải tồn tại **và thuộc đúng `user_id`(+`project_id`) của job** (chặn LLM bịa/gợi ý id của user khác — kiểm tra ở repository bằng query có điều kiện ownership, không tin payload), xung đột `update`+`delete` cùng một id trong cùng batch → reject toàn bộ batch (fail-safe: log + metric, không áp một phần).
   - Thực thi đồng bộ **PostgreSQL + Qdrant** (xóa/cập nhật cả vector cũ trong Qdrant để tránh recall ra thông tin đã bị thay thế) theo quy tắc nhất quán ở Tier 5 dưới đây.
   - **Guardrail nội dung:** không lưu secret/token/password/API key đầy đủ vào memory (chỉ được lưu prefix đã mask, theo quy tắc audit ở `PROJECT_ARCHITECTURE.md` mục 3); prompt trích xuất ghi rõ điều này.

---

## 3. Tác động lên Kiến trúc 6 Tầng (Strict Bottom-Up theo `PROJECT_ARCHITECTURE.md`)

Mọi thay đổi schema và service mới **bắt buộc** triển khai từ Tier 1 → Tier 6:

1. **Tier 1 — Models & Enums (`app/models/`, `app/shared/enums.py` + Alembic):**
   - Cập nhật [`app/shared/enums.py`](./backend/app/shared/enums.py): thêm `MemoryLayer` (`L1_TRACE`, `L2_PROJECT`, `L3_GLOBAL`), `MemoryOperation` (`ADD`, `UPDATE`, `DELETE`) và `MemorySurface` cho L1 (`CHAT`, `DOCUMENT`, `PREFERENCE` — chỉ 3 giá trị này ở M2).
   - Cập nhật [`app/models/user_memory.py`](./backend/app/models/user_memory.py):
     - Thêm `project_id: Mapped[uuid.UUID | None]` (FK `projects.id`, `ondelete="CASCADE"`, indexed — `NULL` cho L3, có giá trị cho L2).
     - Thêm `memory_layer: Mapped[MemoryLayer]` (mặc định `L3_GLOBAL` để tương thích ngược dữ liệu cũ — đúng vì mọi memory cũ vốn là global).
     - Thêm `source_task_id: Mapped[uuid.UUID | None]`, `last_accessed_at: Mapped[datetime | None]`.
     - Thêm `content_hash: Mapped[str]` (Blake3 của nội dung đã chuẩn hóa) + unique **expression** index trên `(user_id, COALESCE(project_id, '00000000-0000-0000-0000-000000000000'::uuid), content_hash) WHERE is_active` (Postgres coi các `NULL` là khác nhau nên index thường không chặn được trùng cho L3 `project_id=NULL`; điều kiện `WHERE is_active` để bản đã soft-delete không chặn việc thêm lại cùng nội dung) — chống ghi trùng khi Celery retry và làm dedup rẻ tiền trước cả embedding.
     - **Chốt soft-delete thay cho "hoặc":** `is_active: Mapped[bool]` (mặc định `true`). Consolidator `UPDATE`/`DELETE` set `is_active=false` cho bản cũ (giữ audit trail); user tự xóa qua API (Tier 6) thì hard-delete cả Postgres + Qdrant. Mọi recall bắt buộc lọc `is_active=true`.
   - Thêm model `MemoryEvent` (`app/models/memory_event.py`) cho L1 stamps: `user_id`, `project_id`, `surface`, `label` (`String(200)`), `created_at` (index `(user_id, created_at DESC)`). `label` phải suy ra từ tiêu đề/file/câu hỏi đã sanitize (cắt 200 ký tự, một dòng, **không chứa secret/PII thô** — không lưu nguyên văn directive nếu chứa token/credential). Thêm retention: Celery beat purge `MemoryEvent` quá 90 ngày.
   - Tạo Alembic migration tương ứng **kèm backfill 2 việc**:
     1. Postgres: `memory_layer='l3_global'`, `is_active=true`, tính `content_hash` cho các row cũ.
     2. Qdrant: job one-off scroll toàn bộ collection `user_memories` và set payload `project_id=""`, `memory_layer="l3_global"` cho point cũ — nếu không, filter theo project sẽ **sót mọi memory cũ** (condition trên field không tồn tại trong payload không match). Trong thời gian chuyển đổi, recall phải chấp nhận point thiếu field (fallback rule), sau backfill mới siết chặt.

2. **Tier 2 — Schemas & DTOs (`app/schemas/dto/memory.py`):**
   - `UserMemoryCreateDTO`, `UserMemoryUpdateDTO`, `UserMemoryResponseDTO` (`model_config = ConfigDict(from_attributes=True)`).
   - `MemoryConsolidationOpDTO` (`op`, `target_id`, `layer`, `memory_type`, `content`, `reason` cho delete).
   - `MemoryRecallContextDTO`: chứa `l1_recent` (kèm `days_ago`), `l2_project`, `l3_global`.

3. **Tier 3 — Repositories (`app/repositories/`):**
   - `UserMemoryRepository` (kế thừa `BaseRepository`): query theo `user_id` + `project_id` + `memory_layer`, batch update `last_accessed_at`, soft-delete/hard-delete theo `id`.
   - `MemoryEventRepository`: insert stamp L1 và query `recent_stamps(user_id, project_id, days=7, limit=20)`.

4. **Tier 4 — Unit of Work (`app/core/unit_of_work.py`):**
   - Đăng ký `user_memories: UserMemoryRepository` và `memory_events: MemoryEventRepository` trong `UnitOfWork` để đảm bảo commit/rollback nguyên tử khi consolidator chạy nhiều ops (`add` + `update` + `delete`) cùng lúc.

5. **Tier 5 — Services, Steps & Celery Tasks (`app/services/`, `app/tasks/`):**
   - Nâng cấp [`app/services/agent/memory_service.py`](./backend/app/services/agent/memory_service.py):
     - Gắn `@service_boundary(...)` và logger chuẩn module cho mọi public method.
     - Bảo toàn toàn bộ `run_db_task` / `asyncio.to_thread` cho DB & Qdrant.
     - **Quy tắc Qdrant Sync (theo `PROJECT_ARCHITECTURE.md` mục 4):**
       - Payload upsert bắt buộc có đủ: `user_id`, `project_id` (hoặc `""`), `memory_layer`, `memory_type`, `content`.
       - Khi `update` hoặc `delete` memory: **bắt buộc** xóa vector cũ qua `qdrant_manager.delete_vectors_by_filter` (theo `embedding_id` hoặc `memory_id`) — thứ tự DB-commit-trước/vector-sau theo mục ngay dưới.
       - **Thứ tự nhất quán Postgres↔Qdrant (Postgres là nguồn sự thật):** commit transaction DB **trước**, xóa vector cũ **sau** khi commit; xóa vector fail → không rollback DB, ghi metric + enqueue `resync_memory_vector_task` thử lại (eventual consistency, có trần retry). Ngược lại **không được** lưu DB khi upsert vector fail — hành vi hiện tại ở `save_memory` ("Qdrant fail vẫn lưu Postgres") phải đảo ngược: upsert fail ⇒ không insert row (hoặc pending-sync để job nền xử lý), tuyệt đối không tạo `embedding_id` mồ côi. **Cascade cleanup ngoài DB:** FK `ondelete=CASCADE` chỉ xóa Postgres — khi xóa project/user ở Tier 5, bắt buộc xóa vector theo filter `project_id`/`user_id`.
        - Deduplication: check `content_hash` trước (rẻ nhất, chống Celery retry ghi trùng), rồi cosine similarity ngưỡng cao (>= 0.92) trước khi gọi embedding/upsert dư thừa. Batch nhiều memory gom vào **một** `UnitOfWork` transaction (hiện extractor commit từng memory một). Embedding lấy qua `LLMGateway.embed()`.
   - Tạo `MemoryConsolidatorService` + Celery task `app/tasks/memory_tasks.py`: chạy async hậu xử lý qua `LLMGateway.complete()`.
   - Tích hợp `SpillStore` & `ContextCompactor` vào host (`runtime/loop.py`), `build_working_memory` (`steps/reasoning.py`), `executor` observation và `ChatStreamPreparer.build_conversation_context` (`services/chat/preparer.py`) — xem lưu ý 2 tầng ở Trụ cột A. Thêm primitive `sdk.read_spill()` ở cả local SDK và runner SDK.

6. **Tier 6 — API Controllers (`app/api/controllers/memory.py`, `app/api/routes/routers.py`):**
   - Thêm endpoint quản lý memory cho người dùng (`GET /memories` lọc theo `project_id`/`layer`/`is_active` có pagination, `PATCH /memories/{memory_id}` để user sửa memory sai, `DELETE /memories/{memory_id}`) dùng `Depends(get_current_user)` và trả về DTO chuẩn. Mọi thao tác đều enforce ownership ở repository (`user_id` của request), không chỉ filter ở controller.
   - Ghi audit log (`log_audit_event`: `memory.delete`, `memory.update`) khi user chủ động xóa/sửa memory — bổ sung vào danh sách trigger ở `PROJECT_ARCHITECTURE.md` mục 3 khi triển khai.
   - **Feature flags + metrics (bắt buộc cho prod, bản đầu thiếu):** settings `MEMORY_SPILL_ENABLED`, `MEMORY_CONSOLIDATION_ENABLED` (tắt khẩn cấp không cần deploy lại code), `MEMORY_RECALL_ENABLED` để tắt recall/embed khi Qdrant lỗi hàng loạt. Prometheus metrics: số memory extracted/ops applied/rejected/theo loại, số dedup hit, recall fallback-to-DB rate, spill bytes + tokens saved, compaction tokens saved. Log chuẩn module + `@service_boundary` cho mọi public method như các service Tier 5 khác.

---

## 4. Lộ trình Thực hiện Từng Pha

| Phase | Nội dung | Effort ước tính | Phụ thuộc |
|---|---|---|---|
| **M0** | Working Memory: `SpillStore` (+ `sdk.read_spill`) + `ContextCompactor` 2 tầng + Token Budget | 3–4 ngày | ✅ Tiên quyết 1.1 đã thỏa mãn — **làm được ngay** |
| **M1** | Tier 1–5 nâng cấp `UserMemory` (`project_id`, `layer`, `content_hash`) + backfill Qdrant + Consolidator `add/update/delete` + Qdrant sync | 4–5 ngày | Song song được với M0 (khác file), nhưng recall 3-layer ở M2 phụ thuộc M1 xong |
| **M2** | L1 `MemoryEvent` (`days_ago`) + `PlanPhase` 3-layer recall + Celery `memory_tasks` | 3–4 ngày | Xong M1 |
| **M3** | Tier 6 API quản lý Memory cho User + UI Memory Picker/Viewer (tùy chọn) | 2–3 ngày | Xong M2 |

### Chi tiết từng Phase:
- **Phase M0 (Working Memory — học `deepseek-harness`):**
  1. Tạo `SpillStore` ghi payload lớn ra `state_dir/spill/` khi vượt ngưỡng, trả về locator + preview.
  2. Cập nhật `build_working_memory` (`steps/reasoning.py`) + `build_conversation_context` (`services/chat/preparer.py`) để nén `conversation_history` dài (giữ `citation_evidence`) và rút gọn `turn_summaries` cũ hơn 3 lượt; thêm `sdk.read_spill()` (local + runner SDK) để model đọc lại phần đã spill có bounds.
  3. Unit test: kiểm tra token count của `working_memory` bị chặn trần ổn định qua 10 turns dài; test spill locator không đọc được file ngoài run, test compaction giữ citation của follow-up.

- **Phase M1 (Consolidator & Qdrant Sync — học `DeepTutor`):**
  1. Thực hiện Bottom-Up Tier 1→4 cho `UserMemory` (`project_id`, `memory_layer`, `is_active`).
  2. Viết `MemoryConsolidatorService`: nhận directive gốc + `turn_summaries` + top-K existing memories (đã lọc ownership/project) → gọi `LLMGateway.complete()` → thực thi `ADD / UPDATE / DELETE` trong 1 `UnitOfWork` + đồng bộ Qdrant (`delete_vectors_by_filter` khi update/delete).
  3. Unit test: kiểm tra khi user đổi preference ("chuyển từ port 8000 sang 9000"), bản ghi cũ bị `UPDATE`/`DELETE` cả ở Postgres lẫn Qdrant, không còn recall ra bản cũ; test thêm: batch chứa `target_id` của user khác bị reject toàn bộ, Celery retry cùng `source_task_id` không tạo trùng (nhờ `content_hash`), Qdrant upsert fail thì không tồn tại row mồ côi trong Postgres, explicit `UserPreference` không bị consolidator ghi đè.

- **Phase M2 (L1 Recent Stamps + 3-Layer Recall):**
  1. Thực hiện Bottom-Up Tier 1→4 cho `MemoryEvent` (L1).
  2. Gắn hook ghi L1 stamp **fire-and-forget** qua `run_db_task` (không chặn luồng chính) tại đúng 3 điểm: (1) `chat` — lúc tạo user message trong `ChatStreamPreparer` (label = directive đã sanitize, cắt ~120 ký tự ở word boundary; SaC run đã nằm trong surface này, không stamp riêng); (2) `document` — lúc ingestion chuyển document sang `READY` (không phải lúc upload bắt đầu, tránh stamp rác khi upload fail; label = tên file); (3) `preference` — sau khi `SettingsService` cập nhật preference thành công (label = danh sách key thay đổi, không gồm value nhạy cảm). Lỗi ghi stamp chỉ log warning.
  3. Cập nhật `MemoryService.recall_context(user_id, project_id, query)` trả về `MemoryRecallContextDTO` gồm L1 (`days_ago`, mặc định cửa sổ 7 ngày, limit 20, dedup theo `(surface, label chuẩn hóa)` giữ bản mới nhất như DeepTutor `_newest_first`, preference global vẫn hiện dù đang ở project khác), L2 (`project_id`), L3 (global), và inject có cấu trúc ở `PlanPhase`.
  4. Chuyển `MemoryExtractionStep` sang enqueue Celery `consolidate_user_memory_task` để không giữ tài nguyên trên luồng SSE.

- **Phase M3 (User Control API — Tùy chọn):**
  1. Thêm `GET /memories` (lọc theo `project_id`, `layer`, có pagination), `PATCH /memories/{id}` và `DELETE /memories/{id}` ở Tier 6 kèm audit log.
  2. (Nếu cần) Thêm frontend viewer để user xem/xóa memory như `DeepTutor/web/components/memory/`.

---

## 5. Tiêu chí Nghiệm thu (Definition of Done)

- [ ] **Tuân thủ 6-tier & Bottom-Up:** Mọi thay đổi model → DTO → repo → UoW → service → controller đi đúng thứ tự trong `PROJECT_ARCHITECTURE.md`, mọi service method có `@service_boundary`.
- [ ] **0 Sync Blocking trên Event Loop:** Mọi thao tác Postgres, Qdrant, Redis của `MemoryService` và `MemoryConsolidatorService` chạy qua `run_db_task` / `asyncio.to_thread` hoặc Celery worker.
- [ ] **Không rác / không mâu thuẫn LTM:** Test kịch bản cập nhật thông tin (vd đổi framework/port/preference) chứng minh memory cũ được update/delete sạch ở cả PostgreSQL và Qdrant.
- [ ] **Phân tách L2 & L3:** Memory của `project A` không bị rò rỉ sang `project B`.
- [ ] **Working Memory có trần token:** Phiên SaC 8–10 turns với tool output lớn không làm tràn context window nhờ `SpillStore` và `ContextCompactor`.
- [ ] **Fail-safe tuyệt đối:** Lỗi ở L1 stamp hoặc `consolidate_user_memory_task` chỉ log warning/error, **không bao giờ** làm fail câu trả lời SSE chính của user.
- [ ] **Không mồ côi vector & không mất dữ liệu khi lệch 2 store:** Không tồn tại row Postgres thiếu vector (và ngược lại quá ngưỡng retry `resync`); xóa project/user xóa cả vector Qdrant; memory cũ trước migration vẫn recall được sau backfill payload.
- [ ] **Vận hành được:** Có feature flag tắt từng phần (`MEMORY_SPILL_ENABLED`, `MEMORY_CONSOLIDATION_ENABLED`, `MEMORY_RECALL_ENABLED`) và Prometheus metrics cho ops/dedup/spill/compaction/recall-fallback; mọi memory do consolidator ghi đều tôn trọng explicit `UserPreference` và ownership khi áp ops.
