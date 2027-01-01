# RAGFlash Backend — Bản đồ graph cho agent

> Đây là điểm vào duy nhất. Code trong `app/`, `main.py`, `runner/` đã được dọn sạch
> comment/docstring (chỉ còn directive kỹ thuật như `# type: ignore`, `# noqa`,
> `# pragma: no cover`). Mọi tri thức "tại sao" nằm trong bộ file này, không nằm trong code.
> File nào thuộc node nào được ghi đầy đủ ở từng node — tra bằng đường dẫn file.

## Cách dùng khi nhận một nhiệm vụ

1. Định vị nhiệm vụ vào 1 node chính theo bảng dưới.
2. Đọc node đó: mục Flow + Invariants trước, bảng File chính để biết sửa ở đâu.
3. Làm theo các link "Liên kết graph" — chỉ đọc thêm node kề (upstream/downstream), không đọc toàn dự án.
4. Chạy các test liệt kê ở cuối node đó (chạy từ thư mục `backend/`: `.venv/Scripts/python.exe -m pytest <test> -q`).

## Bản đồ node

| Node | Chủ đề | File chính để bắt đầu |
|---|---|---|
| [01](01-bootstrap-config.md) | Bootstrap, config, runtime-config, Celery app | `main.py`, `app/config/settings.py`, `app/api/routes/routers.py` |
| [02](02-auth-users-settings.md) | Auth, user, preferences, settings, quota, usage | `app/core/security.py`, `app/api/dependencies/auth.py`, `app/services/user/` |
| [03](03-projects-documents.md) | Project, document, chunk CRUD | `app/services/project/project_service.py`, `app/services/document/document_service.py` |
| [04](04-ingestion.md) | Ingestion pipeline (9 handler) + upload/reindex | `app/rag/ingestion/ingestion_pipeline.py`, `app/services/rag/ingestion/ingestion_service.py` |
| [05](05-parsing.md) | Parsing PDF/Office → markdown + cache theo chữ ký parser | `app/rag/parsing/service.py`, `app/rag/parsing/engines/pymupdf4llm/engine.py` |
| [06](06-embeddings-vectorstore.md) | Embeddings + Qdrant | `app/rag/embeddings/manager.py`, `app/core/qdrant.py` |
| [07](07-retrieval-search-citations.md) | Hybrid retrieval, rerank, search API, citation evidence, source preview | `app/services/rag/hybrid_retrieval.py`, `app/services/search/search_service.py`, `app/services/rag/citation_evidence.py` |
| [08](08-llm-provider-gateway.md) | LLM provider/gateway/resolver/key-pool/retry/BYOK | `app/services/llm/gateway.py`, `app/core/llm/resolver.py`, `app/core/llm/catalog.py` |
| [09](09-chat-sessions-streaming.md) | Chat session/message CRUD, stream SSE, resume, compaction, event log v2 | `app/services/chat/stream.py`, `app/services/chat/preparer.py` |
| [10](10-agent-runtime.md) | Agent loop runtime: dispatch theo strategy, cancellation, stream bus, telemetry, budget | `app/services/agent/runtime/loop.py`, `app/services/agent/runtime/loop_context.py` |
| [11](11-agent-modes.md) | Agent modes: normal/chat/plan/sac, registry, router | `app/services/agent/modes/registry.py`, `app/services/agent/modes/router.py` |
| [12](12-agent-slash-commands.md) | Slash commands (/explain, /compare, /sac, /plan...) | `app/services/agent/commands.py` |
| [13](13-agent-steps.md) | Pipeline steps: planner/reasoner/executor/validators/finalizer | `app/services/agent/steps/planner.py`, `.../executor.py`, `.../finalizer.py` |
| [14](14-agent-tools.md) | Tool catalog + registry + facet pipeline + prompts `.txt` | `app/services/agent/tools/registry.py`, `app/services/agent/tools/catalog/__init__.py`, `app/services/agent/prompts/` |
| [15](15-memory.md) | Memory L1/L2/L3, recall, consolidator, memory API, celery memory tasks | `app/services/agent/memory_service.py`, `app/services/agent/memory_consolidator.py` |
| [16](16-sac-sdk-runner.md) | Search-as-Code SDK (in-process + RPC) + runner server + internal SDK API | `app/sdk/__init__.py`, `app/api/controllers/internal_sdk.py`, `runner/server.py` |
| [17](17-guardrails-sandbox.md) | Guardrails (injection, redactor, alignment) + sandbox executor | `app/guardrails/sandbox.py`, `app/guardrails/router.py` |
| [18](18-observability-audit.md) | Metrics (Prometheus), tracing/OTEL, Langfuse, audit log, stage timing | `app/observability/metrics.py`, `app/core/langfuse_tracing.py`, `app/core/audit.py` |
| [19](19-data-layer.md) | Models/base, repositories/base, UnitOfWork, enums, migrations | `app/models/base.py`, `app/repositories/base.py`, `app/core/unit_of_work.py` |
| [20](20-api-layer-crosscutting.md) | Convention API/DTO + core utilities dùng chung (redis cache, retry, validators...) | `app/services/core/base.py`, `app/core/validators.py`, `app/shared/` |
| [21](21-background-tasks.md) | Celery tasks: ingestion, chat semantic-cache, memory, session-events lifecycle | `app/tasks/ingestion_tasks.py`, `app/tasks/memory_tasks.py`, `app/tasks/session_event_tasks.py`, `app/tasks/chat_tasks.py` |
| [22](22-testing-eval-ops.md) | Tests, scripts eval/backfill, benchmarks, docker/deploy | `tests/`, `scripts/eval_golden.py`, `docker/docker-compose.production.yml` |

## Graph luồng chính (runtime)

```mermaid
flowchart TD
    FE[Frontend / Client] -->|"POST /api/v1/chat/stream"| S09["09 ChatStreamService.prepare_stream"]
    S09 -->|"mode resolve (fail-closed)"| N11["11 ModeRouter"]
    S09 -->|"slash commands"| N12["12 commands"]
    S09 --> N10["10 AgentLoopRunner._dispatch_run"]
    N10 -->|"FREE_LOOP: chat"| FL["free_loop_runner"]
    N10 -->|"search_loop + synthesis_loop"| N13["13 steps / facet pipeline"]
    N10 -->|"PLAN_GATED_LOOP"| GATE["planner → present plan document persisted on session + journal events; approval via POST /chat-sessions/{id}/plan/approve"]
    N13 --> N14["14 tools: retrieval / sandbox / compose..."]
    FL --> N14
    N14 -->|"sdk retrieve/fanout"| N16["16 SDK low-level retrieval"]
    N16 --> N07["07 hybrid retrieval + rerank"]
    N07 --> N06["06 embeddings + Qdrant"]
    N13 -->|"sandbox.exec"| N17["17 SandboxExecutor → runner/"]
    N13 -->|"mọi lời gọi LLM"| N08["08 LLMGateway → provider adapters"]
    N13 -->|"cuối run"| N15["15 memory_extractor → consolidator"]
    S09 -->|"semantic cache / compaction / event journal"| DB[("Postgres + Redis + Qdrant")]
    UPL["Upload / reindex"] --> N04["04 IngestionPipeline (9 handlers)"]
    N04 --> N05["05 parsing (pymupdf4llm)"]
    N04 --> N06
    N04 -->|"summary"| N08
    T21["21 Celery tasks"] -.->|"kích hoạt / retry / dead-letter"| N04
    T21 -.-> N15
    T21 -.-> S09
    N18["18 observability"] -.->|"ghi metrics/trace/audit mọi node"| S09
```

## Đọc theo nhiệm vụ thường gặp

- **Sửa cách trả lời/chat**: [09](09-chat-sessions-streaming.md) → [11](11-agent-modes.md) → [10](10-agent-runtime.md) → [13](13-agent-steps.md)/[14](14-agent-tools.md).
- **Thêm provider/model LLM**: [08](08-llm-provider-gateway.md) (catalog + resolver + adapter), test `tests/test_llm_provider_catalog.py`, `tests/test_llm_resolver.py`.
- **Thêm slash command**: [12](12-agent-slash-commands.md) (chỉ sửa `commands.py`) + kiểm tra wiring ở [09](09-chat-sessions-streaming.md) `stream_preflight.py`.
- **Thêm mode mới**: [11](11-agent-modes.md) (registry + contract) + dispatch ở [10](10-agent-runtime.md) `loop.py` + settings `AGENT_MODES_ENABLED`.
- **Sửa memory**: [15](15-memory.md) → [21](21-background-tasks.md) (consolidation/resync) → tool `memory.recall_context` ở [14](14-agent-tools.md).
- **Sửa ingestion**: [04](04-ingestion.md) → [05](05-parsing.md) → [06](06-embeddings-vectorstore.md) → [21](21-background-tasks.md) `ingestion_tasks.py`.
- **Lỗi stream/resume/compaction**: [09](09-chat-sessions-streaming.md) (event journal là nguồn sự thật) + `docs/compaction-and-event-log.md` ở thư mục cha.
- **Thêm bảng/cột DB**: [19](19-data-layer.md) + tạo migration trong `migrations/versions/`, xem [22](22-testing-eval-ops.md).

## Quy ước toàn dự án (mọi node)

- Layering: `api/controllers` (HTTP, mỏng) → `services/*` (nghiệp vụ) → `repositories/*` (SQLAlchemy) → `models/*`; DTO ở `schemas/dto/`. Xem [20](20-api-layer-crosscutting.md).
- DB qua `UnitOfWork` (`app/core/unit_of_work.py`); controller cấp `Session` + `uow_factory`. Code async **không** dùng session trực tiếp — phải qua `run_db_task` ([10](10-agent-runtime.md), `runtime/db.py`): session tạo trong worker thread, chỉ plain data qua biên thread.
- Mọi lời gọi LLM qua **một cửa**: `get_llm_gateway()` / `prepare_gateway_call()` ở [08](08-llm-provider-gateway.md). Không gọi provider SDK trực tiếp ngoài `core/llm/adapters/`.
- Prompt hệ thống là file `.txt` trong `app/services/agent/prompts/`, nạp bằng `load_prompt`/`render_prompt` ($template). Không hardcode prompt dài trong code.
- Đổi cấu hình runtime không cần restart bằng `RuntimeConfigService` (DB `system_configs` + redis cache) — [01](01-bootstrap-config.md).
- Tài liệu cũ ở `../` (`compaction-and-event-log.md`, `session-events-v2.md`, `followup-history-architecture.md`, `normal-free-loop-pattern.md`, `CRUD_PATTERN.md`, `SINGLE_VPS_DEPLOYMENT.md`) vẫn còn giá trị; bộ graph này là bản đồ vào, không thay thế chúng.

## Tài liệu tham chiếu sinh tự động (đừng sửa tay)

Các file sau được sinh bởi `backend/scripts/graph_docs_check.py --write-all` từ code thật; sửa nội dung bằng cách sửa code nguồn rồi chạy lại lệnh đó. Chạy `scripts/graph_docs_check.py` (không tham số) để kiểm tra phủ file, link hỏng và độ tươi của chúng:

| File | Nội dung |
|---|---|
| [`graph.json`](graph.json) | Máy đọc được: `files` (đường dẫn → node), `nodes` (node → md + danh sách file), `edges` (cạnh import giữa các node) |
| [`reference-env.md`](reference-env.md) | Toàn bộ trường của `Settings` ([01](01-bootstrap-config.md)) |
| [`reference-routes.md`](reference-routes.md) | Toàn bộ API route (method + path + handler + node) |
| [`reference-tables.md`](reference-tables.md) | Bảng DB, model, khóa ngoại và danh sách migrations ([19](19-data-layer.md)) |
| [`reference-tests.md`](reference-tests.md) | Danh mục mọi file test ([22](22-testing-eval-ops.md)) |
| [`reference-tools.md`](reference-tools.md) | Catalog tool của agent + `tools_used` theo mode ([14](14-agent-tools.md)) |

## Tài liệu đồng hành (viết tay, không sinh)

| File | Vai trò |
|---|---|
| [`glossary.md`](glossary.md) | Định nghĩa một dòng cho thuật ngữ dùng chung (facet, SAC task, spill, checkpoint...); mỗi thuật ngữ chỉ có một nhà ở node sở hữu |
| [`cookbook.md`](cookbook.md) | Công thức từng bước cho việc thường gặp: thêm endpoint/provider/tool/slash command/mode/ingestion handler, và chạy thử local — kèm bước verify cho từng việc |
