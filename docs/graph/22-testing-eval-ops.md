# 22 — Testing, Eval, Scripts & Vận hành/Deploy

> Cách kiểm chứng thay đổi (115+ file test pytest theo domain), các script eval/backfill dùng tay khi vận hành, benchmark Search-as-Code, và hạ tầng đóng gói (Dockerfile, compose, sandbox image, observability stack).
> ← INDEX: [README.md](README.md)

## 1. Việc của node này

- Node này **làm**: là bản đồ "muốn kiểm tra cái gì thì chạy test/script nào" và mô tả các thành phần ngoài code ứng dụng (deploy, hạ tầng).
- Node này **không làm**: chứa logic ứng dụng — `tests/`, `scripts/`, `benchmarks/`, `docker/` không import ngược vào `app/`.

## 2. Test (chạy từ `backend/`)

```powershell
.venv/Scripts/python.exe -m pytest <test-file> -q          # một domain
.venv/Scripts/python.exe -m pytest tests/test_memory.py tests/test_memory_api.py -q
.venv/Scripts/python.exe -m pytest -q                      # toàn bộ (chậm, ~8 phút)
```

Cấu hình ở `[tool.pytest.ini_options]` trong `pyproject.toml` (`testpaths=["tests"]`). Test `test_live_llm_smoke.py` gọi LLM thật — chỉ chạy khi có chủ đích.

### Ánh xạ domain → test chính

| Node | Test |
|---|---|
| [01](01-bootstrap-config.md) | `test_admin_runtime_config.py`, `test_runtime_flag.py` |
| [02](02-auth-users-settings.md) | `test_auth_tokens.py`, `test_auth_caching.py`, `test_user_preferences.py`, `test_user_llm_keys.py`, `test_byok.py` |
| [03](03-projects-documents.md) | `test_project_service_delete.py`, `test_project_files_caching.py`, `test_document_summary.py` |
| [04](04-ingestion.md) | `test_ingestion_state_machine.py`, `test_ingestion_reconciliation.py`, `test_parse_handler.py`, `test_page_aware_ingestion_metadata.py` |
| [05](05-parsing.md) | `test_parsing.py`, `test_phase4_pdf_integration.py`, `test_page_aware_metadata.py` |
| [06](06-embeddings-vectorstore.md) | `test_hybrid_retrieval.py`, `test_semantic_cache.py` |
| [07](07-retrieval-search-citations.md) | `test_retrieval_quality_gates.py`, `test_retrieval_artifacts.py`, `test_phase5_source_preview.py`, `test_phase6_reranker_citation.py`, `test_phase7_citations.py` |
| [08](08-llm-provider-gateway.md) | Nhóm `test_llm_*.py` (gateway contract/resolver/catalog/circuit-breaker/client-pool/native-adapters/discovery/pricing/reasoning/timeout/watchdog), `test_redis_key_pool.py`, `test_token_usage_tracking.py`, `test_capability_routing.py` |
| [09](09-chat-sessions-streaming.md) | `test_chat_free_loop.py`, nhóm `test_stream_*.py`, `test_sse_adapter.py`, `test_sse_contract_golden.py`, nhóm `test_session_*.py`, `test_history_compaction_recovery.py`, `test_history_followup.py`, `test_semantic_cache.py`, `test_direct_rag_fallback.py`, `test_direct_rag_gateway.py` |
| [10](10-agent-runtime.md) | `test_agent_graph.py`, `test_agent_mode_wiring.py`, `test_native_loop.py`, `test_native_loop_continuation.py`, `test_native_vs_golden.py`, `test_parity_native_langgraph.py`, `test_react_nodes.py`, `test_cancellation_controller.py`, `test_budget_step_accounting.py`, `test_async_db_hot_path.py`, `test_telemetry_recorder.py`, `test_tool_token_audit.py`, `test_agent_tool_call_audit.py` |
| [11](11-agent-modes.md) | `test_agent_mode_wiring.py`, `test_agent_plan_mode.py`, `test_capability_routing.py` |
| [12](12-agent-slash-commands.md) | `test_agent_commands.py`, `test_exhaustive_evidence.py` |
| [13](13-agent-steps.md) | `test_react_nodes.py`, `test_planner_parallel_seed.py`, `test_compute_completion.py`, `test_band_consistency.py`, `test_quality_gate.py`, `test_citation_codeblocks.py`, `test_citation_mode.py`, `test_response_language.py` |
| [14](14-agent-tools.md) | Nhóm `test_agent_tools_*.py`, `test_agent_prompts.py`, `test_tool_capability_gate.py`, `test_facet_grouping.py` |
| [15](15-memory.md) | `test_memory.py`, `test_memory_api.py`, `test_memory_l1_recall.py`, `test_memory_working_memory.py`, `test_memory_consolidator.py` |
| [16](16-sac-sdk-runner.md) | `test_sac_api_stream.py`, `test_internal_sdk_retrieval.py`, `test_fanout_batch.py`, `test_fanout_semantics.py`, `test_fanout_evidence_semantics.py`, `test_runner_cancel.py`, `test_sdk.py` |
| [17](17-guardrails-sandbox.md) | `test_guardrails.py`, `test_sandbox.py`, `test_sandbox_cancel.py`, `test_runner_cancel.py` |
| [18](18-observability-audit.md) | `test_audit.py`, `test_langfuse.py`, `test_telemetry_recorder.py` |
| [19](19-data-layer.md) | `test_async_db_hot_path.py` (+ migration kiểm tay bằng `alembic upgrade head`) |
| [20](20-api-layer-crosscutting.md) | `test_redis_caching.py`, `test_redis_rate_limiter.py`, `test_retry_backoff.py`, `test_response_language.py` |
| [21](21-background-tasks.md) | `test_ingestion_state_machine.py`, `test_semantic_cache.py`, `test_memory_consolidator.py`, `test_session_event_lifecycle.py` |

Mỗi node còn liệt kê test riêng ở mục cuối của file node đó.

## 3. Scripts vận hành/eval (`backend/scripts/`)

| Script | Việc |
|---|---|
| `scripts/eval_golden.py` | Chạy bộ câu hỏi golden, chấm điểm retrieval/answer end-to-end |
| `scripts/eval_grader.py` | Grader dùng chung cho eval |
| `scripts/evaluate_rag.py` | Đánh giá RAG nhanh trên tập mẫu |
| `scripts/backfill_session_events.py` | Dựng `session_events` từ messages cũ (lifecycle ở [09](09-chat-sessions-streaming.md)/[21](21-background-tasks.md)) |
| `scripts/backfill_history_checkpoints.py` | Tạo checkpoint nén lịch sử cho session cũ |
| `scripts/backfill_memory_payloads.py` | Bù payload/vector memory cũ ([15](15-memory.md)) |
| `scripts/retention_session_events.py` | Dọn/retention events theo hạn dùng |
| `scripts/preload_reranker.py` | Tải trước model reranker ([07](07-retrieval-search-citations.md)) |
| `scripts/graph_docs_check.py` | Kiểm tra bộ docs graph: file nào chưa thuộc node, link hỏng, file sinh (`graph.json`, `reference-*.md`) lỗi thời. Chạy không tham số để kiểm tra; `--write-all` để sinh lại các file đó sau khi đổi code. Đây là chốt chống trôi của graph — chạy trước khi giao việc liên quan cấu trúc/docs; CI (`.github/workflows/ci.yml`) tự chạy script này ở mỗi push/PR vào `main` cùng smoke test có Postgres service + migration, còn full suite chỉ chạy tay bằng `workflow_dispatch` (`continue-on-error` vì còn 31 lỗi tồn đọng đã biết) |

Báo cáo eval nằm ở `backend/eval_reports/`; benchmark ở `benchmarks/sac_benchmark.py` + `benchmarks/questions.json` (kết quả trong `benchmarks/results/`).

## 4. Deploy & hạ tầng (`backend/docker/`, `Dockerfile`)

| Thành phần | Đường dẫn | Ghi chú |
|---|---|---|
| App image | `Dockerfile` (gốc backend) | Poetry, python ≥3.11,<3.13 |
| Compose chính | `docker/docker-compose.yml` | Dev stack: app + infra |
| Compose production | `docker/docker-compose.production.yml` | Bản prod 1-VPS, xem thêm `docs/SINGLE_VPS_DEPLOYMENT.md` |
| Observability | `docker/docker-compose.observability.yml` + `docker/prometheus/`, `docker/grafana/` | Prometheus/Grafana cho metrics của [18](18-observability-audit.md) |
| Proxy | `docker/nginx/` | Reverse proxy phía trước app |
| Sandbox image | `docker/sandbox.Dockerfile` + `docker/requirements-sandbox.txt` | Môi trường chạy code không tin cậy của [17](17-guardrails-sandbox.md) |
| Biến môi trường mẫu | `.env.production.example` | Đối chiếu với `app/config/settings.py` ([01](01-bootstrap-config.md)) |

## 5. Invariants / gotchas

- Test là hàng rào chính sau khi code đã hết comment: sửa hành vi ở một node phải chạy test của node đó **và** node kề (liên kết graph), không chỉ test của file vừa sửa.
- `test_live_llm_smoke.py` và các test golden cần dữ liệu/khoá thật — fail vì thiếu env không có nghĩa là hỏng code; phân loại trước khi kết luận regression.
- Script backfill là thao tác một lần trên dữ liệu thật: đọc kỹ trước khi chạy trên production, chúng ghi trực tiếp vào DB của [09](09-chat-sessions-streaming.md)/[15](15-memory.md)/[19](19-data-layer.md).
- Golden/SSE snapshot test (`test_sse_contract_golden.py`, `test_native_vs_golden.py`) sẽ fail khi đổi shape sự kiện chủ đích — đó là tín hiệu để cập nhật snapshot, không phải để xoá test.

## 6. Liên kết graph

- **Upstream**: mọi node qua test tương ứng; quy trình deploy ở [01](01-bootstrap-config.md).
- **Downstream**: hạ tầng ngoài (Docker/Postgres/Redis/Qdrant/Prometheus) — cấu hình ở [01](01-bootstrap-config.md) và mục 4 trên.

## 7. Test của node này

Chính là liệt kê ở mục 2. Kiểm tra nhanh toàn cục: `.venv/Scripts/python.exe -m pytest -q` (kỳ vọng: còn tồn đọng một số failure ở nhóm native-loop/SAC/SSE đã có trên HEAD trước đợt dọn comment — xem ghi chú trong báo cáo bàn giao).
