# Cookbook — Công thức cho việc thường gặp

> Mỗi công thức: các bước chạm file theo đúng thứ tự, kèm bước kiểm chứng (verify) ở cuối. Đây là bản rút gọn-có-thứ-tự của chi tiết trong node sở hữu — làm theo công thức, đọc node khi cần hiểu tại sao.
> Mẫu: deepseek-harness `docs/cookbook/` (how-to từng bước có verify) và DeepTutor `docs-for-dev` (reading-path theo nhiệm vụ).
> ← INDEX: [README.md](README.md)

Điều kiện tiên quyết cho mọi công thức: đã đọc node sở hữu (mục Flow + Invariants), và sau khi thêm/sửa file xong chạy `scripts/graph_docs_check.py --write-all` để sinh lại `graph.json` + các bảng reference.

## 1. Thêm một endpoint + model mới

Theo khuôn mẫu ở [20](20-api-layer-crosscutting.md):

1. DTO trong `app/schemas/dto/<x>.py` (validate tại biên).
2. Model trong `app/models/<x>.py` (kế thừa nền của [19](19-data-layer.md)) + thêm vào `app/models/__init__.py`.
3. Repository trong `app/repositories/<x>.py` kế thừa `BaseRepository`.
4. Service trong `app/services/<domain>/<x>.py` kế thừa `BaseService`, nhận `uow_factory` — service là nơi commit.
5. Controller mỏng trong `app/api/controllers/<x>.py`: `get_current_user` ([02](02-auth-users-settings.md)) → gọi service → trả DTO.
6. Mount trong `app/api/routes/routers.py` — thiếu bước này route không tồn tại.
7. Migration mới trong `migrations/versions/` (`alembic revision --autogenerate`, đọc tay diff).
8. Gán các file mới vào node sở hữu trong `docs/graph/` (ghi đường dẫn đầy đủ), rồi `--write-all`.

Verify: test endpoint vừa thêm chạy xanh; `graph_docs_check.py` OK; migration áp được trên DB rỗng.

## 2. Thêm một LLM provider / model

Chi tiết hợp đồng ở [08](08-llm-provider-gateway.md). Hai trường hợp:

**Provider tương thích OpenAI** (đa số trường hợp) — không cần adapter mới:

1. Thêm `ProviderCatalogEntry` vào `PROVIDER_CATALOG` trong `app/core/llm/catalog.py` (id khớp `normalize_provider`).
2. Đảm bảo id nằm trong `OPENAI_COMPAT_PROVIDERS` (`app/core/llm/types.py`) để `supports_base_url`/tool-calling mặc định đúng.
3. Nếu model có reasoning effort đặc biệt hoặc không hỗ trợ tool-calling: thêm nhánh trong `supported_reasoning_efforts` / `supports_tool_calling` (`catalog.py`).

**Wire API khác hẳn** (như Anthropic/Google):

1. Viết adapter mới trong `app/core/llm/adapters/` theo cùng bề mặt (`complete`/`stream`/`embed`, chuẩn hoá về `LLMStreamChunk`/`LLMResult` của `core/llm/types.py`).
2. Nối vào `LLMGateway._adapter_for` + constructor trong `app/services/llm/gateway.py` (provider anthropic/google đang rẽ nhánh tường minh tại đó).
3. Thêm shim re-export trong `app/services/llm/adapters/` nếu muốn giữ đường import cũ.
4. Thêm catalog entry như trên.

Verify: `tests/test_llm_provider_catalog.py`, `tests/test_llm_resolver.py`, `tests/test_llm_gateway_contract.py`, `tests/test_llm_native_adapters.py`; BYOK của user cho provider mới đi qua `llm_key_resolver` sẵn có.

## 3. Thêm một agent tool

Chi tiết ở [14](14-agent-tools.md):

1. Tạo catalog module `app/services/agent/tools/catalog/<x>.py`: Args model (pydantic) + handler `async def handler(ctx, args) -> ToolResult` + `register_<x>_tools(register)` gọi `register(ToolDefinition(name=..., description=..., args_model=..., handler=..., timeout_s=..., mode=ToolMode.MODEL_CALLABLE, concurrency_safe=..., when_to_use=..., guideline=...))`. Timeout lấy từ `settings.TOOL_TIMEOUT_*_S` — thêm field vào `Settings` nếu chưa có.
2. Đăng ký trong `build_default_registry` (`catalog/__init__.py`): gọi `register_<x>_tools(registry.register)`. Tool chỉ tập đoàn (pipeline) thì đặt sau `register_llm_tools` như compose/verify.
3. Nếu tool chỉ dành cho một số mode/flag: kiểm soát qua `mount.py` (`compose_enabled_tools`/`model_visible_tools`), đừng chỉ sửa danh sách `tools_used`.
4. Khai báo `tools_used` của mode trong `app/services/agent/modes/registry.py` nếu muốn hiển thị/kiểm chứng tính nhất quán với mode ([11](11-agent-modes.md)).
5. Tool đọc dữ liệu lớn: trả `ToolResult` kèm spill locator thay vì nhồi ngữ cảnh; tool ghi audit tự động qua registry (đừng tự ghi song song).

Verify: `tests/test_agent_tools_t0.py` (catalog/mount mặc định), `tests/test_agent_tools_t1_t3_t2.py` (hành vi), rồi `--write-all` để `reference-tools.md` có tool mới.

## 4. Thêm một slash command

Chi tiết ở [12](12-agent-slash-commands.md) — toàn bộ nằm trong `app/services/agent/commands.py`:

1. Thêm một `CommandDefinition` vào `COMMAND_REGISTRY`: `id`, `label`, `detail`, `instruction` (nếu có), `citation_mode` (`"verified"`/`"off"`/None), `exhaustive`, `mode` (nếu lệnh đổi mode), `available`, `applicable_modes` (None = mọi mode; `()` = lệnh đổi mode).
2. Thêm mới mức citation thì phải sửa `merge_command_citation_mode` (hiện tại `verified` thắng `off`).
3. Lệnh chưa sẵn sàng: để `available=False` — FE hiển thị nhóm beta, backend tự lọc khi resolve.

Không cần sửa preflight hay preferences: cả hai đều đọc registry. Verify: `tests/test_agent_commands.py`.

## 5. Thêm một agent mode

Chi tiết ở [11](11-agent-modes.md) và dispatch ở [10](10-agent-runtime.md):

1. Nếu id mới: thêm vào enum `AgentMode` (`modes/contract.py`); strategy mới thì thêm `LoopStrategy`.
2. Viết factory trả `ModeDefinition` (stages/tools_used/loop_strategy/BudgetProfile/approval_gates/memory_profile/fallback_route) trong `modes/registry.py`, đăng ký trong `build_default_mode_registry`.
3. Thêm id vào `AGENT_MODES_ENABLED` (settings) — thiếu bước này mode không bao giờ instantiate (`normal` là ngoại lệ luôn được đăng ký).
4. Nếu strategy mới: thêm nhánh dispatch trong `AgentLoopRunner._dispatch_run` (`runtime/loop.py`); cổng duyệt tương tác chờ người dùng (ask_user/sandbox) dùng `InteractionBroker` sẵn có — phê duyệt plan không qua broker mà theo flow bền của plan mode ([11](11-agent-modes.md), `POST /chat-sessions/{id}/plan/approve`).
5. Nhớ: `tools_used` chỉ là khai báo — gating thật nằm ở mount ([14](14-agent-tools.md)) và strategy dispatch. Mode do client gửi sẽ fail-closed nếu không qua được ba lớp trên.

Verify: `tests/test_agent_mode_wiring.py`, `tests/test_agent_plan_mode.py`.

## 6. Thêm một ingestion handler

Chi tiết ở [04](04-ingestion.md):

1. Viết handler theo đúng hợp đồng hiện có: `async def <x>_handler(uow, document_id, project_id, pipeline_state) -> dict` (xem `handlers/dedup_handler.py`), có decorator `@track_step_duration("<step>")` từ `app/observability/metrics.py`.
2. Đăng ký vào pipeline trong `IngestionPipeline._register_default_handlers` (`app/rag/ingestion/ingestion_pipeline.py`) — thứ tự đăng ký là thứ tự chạy.
3. Thêm entry vào `STEP_METADATA` (trạng thái document/task, phần trăm, label, upper-bound, ước lượng ms) và bảo đảm `pipeline_state` có khóa riêng cho step.
4. Cần provider ngoài (parse/LLM/embed): khai báo qua interface trong `app/rag/ingestion/interfaces.py`, đừng gọi thẳng hạ tầng từ handler nếu đã có interface đó.
5. Tôn trọng resume: step đã xong được ghi vào `PipelineState` và bị bỏ qua khi chạy lại; tôn trọng điểm kiểm tra `CANCELLED`.

Verify: `tests/test_ingestion_state_machine.py`, `tests/test_ingestion_reconciliation.py`, plus test riêng cho handler mới.

## 7. Chạy thử backend từ đầu (local)

Theo mẫu "install → configure → verify" của DeepTutor `AGENT_SETUP.md`, rút gọn cho repo này (chi tiết deploy ở [22](22-testing-eval-ops.md)):

1. Hạ tầng nền: từ `backend/`, `docker compose -f docker/docker-compose.yml up -d` (rabbitmq, redis/valkey, qdrant). Postgres nằm ở `docker-compose.production.yml` (postgres:16) hoặc DB ngoài qua `DATABASE_URL`.
2. Cấu hình: tạo `.env` từ `.env.production.example`, điền khoá tối thiểu (`DATABASE_URL`, `JWT_SECRET_KEY`, `QDRANT_URL`, `REDIS_*`, `CELERY_BROKER_URL`, khoá LLM platform hoặc BYOK qua API).
3. Cài phụ thuộc: Poetry (`pyproject.toml`, python ≥3.11,<3.13) — `poetry install`; thêm reranker thì thêm nhóm tuỳ chọn tương ứng.
4. Migration: `python -m alembic upgrade head`.
5. Chạy app: `uvicorn main:app --host 0.0.0.0 --port 8000` (Dockerfile dùng `--workers 1`; dev có thể thêm `--reload`).
6. Chạy worker (một terminal riêng): `celery -A app.tasks.celery_app worker --loglevel=info --concurrency=4 -Q ingestion`; beat (lịch định kỳ của node 21) là tiến trình riêng `celery -A app.tasks.celery_app beat`.
7. Xác minh: `GET /health` và `GET /health/ready` xanh; đăng ký user qua `/api/v1/auth/register`; upload một PDF nhỏ rồi xem tiến độ ở `/api/v1/ingestion/events`; hỏi một câu ở `/api/v1/chat/stream`.

Lỗi thường gặp: queue ingestion trống (worker chưa chạy hoặc sai `-Q ingestion`), Qdrant trống sau khi đổi `EMBEDDING_DIMENSION` (phải tạo lại collection + reindex, xem [06](06-embeddings-vectorstore.md)), và `.env` đổi mà không restart process tĩnh (chỉ runtime-config mới nóng qua admin API, xem [01](01-bootstrap-config.md)).
