# RAGFlash Backend — Hướng dẫn cho agent

Code trong `app/`, `main.py`, `runner/` đã cố ý không còn comment/docstring. Tri thức dự án nằm ở bộ tài liệu graph, không nằm trong code.

## Mô hình tổng quan

Hai đường chính, mọi thứ khác là phụ trợ cho chúng:

```
Lượt chat:  POST /api/v1/chat/stream (09)
  → ChatStreamService.prepare_stream: validate → resolve mode (11) → slash commands (12)
  → AgentLoopRunner._dispatch_run (10) theo loop-strategy của mode
      ├─ FREE_LOOP (chat) → model tự gọi tool
      └─ grounded: search_loop → synthesis_loop qua steps (13) + tools (14)
  → tools gọi SDK retrieve/fanout (16) → hybrid retrieval + rerank (07) → vector (06)
  → mọi lời gọi LLM qua LLMGateway (08) → adapter provider
  → cuối lượt: ghi journal session_events (09) + memory extraction (15)

Nạp tài liệu: upload (04) → Celery ingest_document (21)
  → pipeline 9 handler: virus_scan → parse (05) → summary (08) → chunk → dedup
    → enrich → embed + Qdrant (06) → link → finalize
```

Mỗi lượt chat đều kết thúc bằng việc ghi nhật ký sự kiện bền (`session_events`, node 09) — đó là nguồn sự thật để replay hội thoại, không phải bộ đệm trong process. Memory (15) recall được bơm vào ngữ cảnh ở bước prepare, không thay thế lịch sử hội thoại.

## Đọc trước khi làm việc

1. Đọc `docs/graph/README.md` — bản đồ 22 node + công thức đọc theo nhiệm vụ.
2. Vào đúng node của nhiệm vụ (mục Flow + Invariants trước), rồi lần theo các link upstream/downstream. Không cần đọc toàn dự án.
3. Tra cứu nhanh bằng dữ liệu sinh tự động trong `docs/graph/`:
   - `graph.json` — máy đọc được: file → node, cạnh import giữa các node.
   - `reference-env.md` — toàn bộ 226 trường `Settings`.
   - `reference-routes.md` — toàn bộ API route.
   - `reference-tables.md` — bảng DB, khóa ngoại, migrations.
   - `reference-tests.md` — danh mục file test.
   - `reference-tools.md` — catalog tool của agent và `tools_used` theo mode.
4. Thuật ngữ một dòng: `docs/graph/glossary.md`. Việc thường gặp (thêm endpoint/provider/tool/mode/command/handler, chạy thử local): `docs/graph/cookbook.md`.
5. Tài liệu sâu cũ ở `docs/` (compaction, session-events...) vẫn có giá trị; graph là bản đồ vào.

## Luật cứng của dự án

- Mọi lời gọi LLM qua một cửa: `get_llm_gateway()` / `prepare_gateway_call()` (`app/services/llm/gateway.py`). Logic nằm ở `app/core/llm/`, `app/services/llm/*` phần lớn là shim re-export.
- Code async không chạm SQLAlchemy session trực tiếp: qua `run_db_task` (`app/services/agent/runtime/db.py`) — session tạo trong worker thread, chỉ plain data qua biên.
- Transaction qua `UnitOfWork`; service là nơi quyết định commit.
- Prompt hệ thống là file `.txt` trong `app/services/agent/prompts/`, nạp bằng `load_prompt`/`render_prompt` — sửa hành vi ngôn ngữ thì sửa `.txt`.
- Mode luôn fail-closed về `normal` (`app/services/agent/modes/`); mode lạ từ client bị bỏ qua.
- Thêm controller phải mount trong `app/api/routes/routers.py`; thêm file mới phải gán nó vào một node trong `docs/graph/` (ghi đường dẫn đầy đủ trong bảng file của node).

## Chạy thử nhanh

```powershell
# từ backend/: hạ tầng nền (rabbitmq, redis, qdrant) — Postgres qua DATABASE_URL hoặc compose production
docker compose -f docker/docker-compose.yml up -d
python -m alembic upgrade head
uvicorn main:app --host 0.0.0.0 --port 8000
celery -A app.tasks.celery_app worker --loglevel=info --concurrency=4 -Q ingestion
```

Trình tự đầy đủ (môi trường `.env`, xác minh `/health`, lỗi thường gặp): cookbook mục 7.

## Kiểm chứng

```powershell
# từ thư mục backend/
.venv/Scripts/python.exe -m pytest <test-của-node> -q
.venv/Scripts/python.exe scripts/graph_docs_check.py            # kiểm tra docs graph: phủ file, link, độ tươi của file sinh
.venv/Scripts/python.exe scripts/graph_docs_check.py --write-all # sinh lại graph.json + các bảng reference sau khi đổi code
```

Chạy script kiểm tra trước khi giao việc liên quan tới cấu trúc/docs. Nếu nó FAIL vì file sinh lỗi thời: chạy `--write-all`, không sửa tay các file `reference-*.md`/`graph.json`. CI (`.github/workflows/ci.yml`) tự chạy script này cùng smoke test (kèm Postgres service + migration) ở mỗi push/PR vào `main`; full test suite chỉ chạy tay qua `workflow_dispatch` và chặn kết quả (blocking).

Lưu ý: test suite hiện còn tồn đọng một số failure ở nhóm native-loop/SAC/SSE có từ trước (đã kiểm chứng trên code gốc) — đối chiếu với danh sách trong `docs/graph/22-testing-eval-ops.md` trước khi kết luận regression do thay đổi của bạn.

Phạm vi của graph: **backend này**. Frontend nằm ở thư mục `chatbot-web-fe/` ngoài backend, chưa có graph riêng.
