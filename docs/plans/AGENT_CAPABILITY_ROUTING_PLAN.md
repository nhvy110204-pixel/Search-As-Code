# AGENT CAPABILITY ROUTING PLAN — Tách SaC khỏi luồng chính, học loop pattern từ DeepTutor

- **Trạng thái:** Draft (chưa triển khai, chờ duyệt)
- **Phạm vi đợt này:** chỉ tầng agent/chat trong backend (`app/services/agent/**`, `app/services/chat/stream.py`).
  Không đổi ingestion, Qdrant, schemas DB, frontend.
- **Nguồn pattern (chỉ DeepTutor — quyết định chủ dự án):**
  - Lõi loop + routing: DeepTutor (`deeptutor/runtime/orchestrator.py`, `deeptutor/runtime/agentic/loop.py`, `tool_dispatch.py`).
  - Hàng rào quanh loop: DeepTutor (`deeptutor/services/sandbox`, pause/terminate signal trong `tool_dispatch.py`); spill dùng cơ chế `spill.read` sẵn có của RAGFlash. Không bê Cordis framework của deepseek-harness.

---

## 1. Mục tiêu

1. Đưa luồng mặc định (mode NORMAL) về một pipeline xác định (facet QA), không codegen, không sandbox — độ trễ và hành vi có trần kiểm soát được.
2. Chuyển đường SaC hiện tại (reasoner → `_pending_code` → executor sandbox) thành mode tùy chọn `sac` (pill mode hoặc slash `/sac`), kèm budget profile và approval gate riêng.
3. Chuẩn hóa loop theo hướng DeepTutor: mỗi capability khai báo protocol riêng (stage được phép, điểm dừng, trần vòng lặp), vi phạm protocol thì repair có trần rồi ép finalization — thay cho các vòng lặp rỗng/im lặng hiện tại.
4. Gắn các chính sách kiểu harness: guard trước `sandbox.exec`, spill cho output lớn.
5. Mọi thay đổi đều sau **một runtime flag duy nhất**, tắt flag là quay lại hành vi cũ nguyên vẹn (đúng cơ chế rollback hiện có với `AGENT_TOOLS_ENABLED`).

Kết quả đo được khi hoàn thành: NORMAL không bao giờ phát event `agent.code`/`agent.sandbox_output`; SAC mode phát shape SSE cũ 100%; eval golden không regress facet nào; không có approval thì sandbox không chạy (test tự động chứng minh).

## 2. Nguyên tắc bất biến (rules) — trích từ kiến trúc hiện hành, mọi đợt đều phải tuân thủ

| # | Rule | Nguồn |
|---|------|-------|
| R1 | **SSE contract frozen:** chuỗi event `message.created → agent.plan → agent.code → … → message.done/error` và shape payload không đổi ở các đợt đầu; thay đổi shape chỉ khi cập nhật golden tests trong cùng đợt. | `docs/plans/AGENT_TOOLS_PROD_PLAN.md` (T2), `tests/test_sse_contract_golden.py` |
| R2 | **6-tier, bottom-up:** chạm schema/DB phải đi Tier 1→6 theo thứ tự; service public gắn `@service_boundary` (miễn trừ plumbing nội bộ như `StreamBus`). | `PROJECT_ARCHITECTURE.md` §1–2 |
| R3 | **Top-level imports only:** cấm inline import trong thân hàm (trừ `TYPE_CHECKING`); các inline import sẵn có trong `stream.py`/`loop.py` chỉ được dọn khi đụng đúng chỗ và không phá vòng circular. | `PROJECT_ARCHITECTURE.md` §5 |
| R4 | **Phase 0.5 threading:** DB session không xuyên thread boundary; thao tác blocking (DB/Qdrant/FS) trong loop phải qua `asyncio.to_thread` với session mở–đóng trong worker thread. | `direct_rag_fallback.py` (Phase 0.5), `AGENT_PROMPTS.md` |
| R5 | **Gateway độc quyền retry/timeout:** SDK `max_retries=0`, retry/backoff và watchdog nằm ở LLM gateway. Loop không thêm tầng retry truyền tải mới; “repair” trong plan này là sửa *protocol output*, không phải retry HTTP. | `LLM_PROVIDERS.md`, `docs/plans/AGENT_LOOP_PROD_REFACTOR_PLAN.md` |
| R6 | **Không thêm dependency mới** khi chưa được duyệt riêng. | `AGENT_PROMPTS.md` |
| R7 | **Backend không bao giờ parse slash prefix từ text** (frozen slice-F rule): FE strip lệnh và gửi field structured (`command`/`mode`). | `app/services/agent/commands.py` docstring |
| R8 | **Fail-closed conventions sẵn có:** mode lạ → NORMAL (`ModeRegistry.get`); tool group chưa cấu hình → không mount (`readiness_flags`). Plan giữ nguyên triết lý này. | `modes/registry.py:117`, `tools/mount.py:67` |
| R9 | **Canary trước khi lật default:** flag mới mặc định `False`, chỉ bật đại trà sau khi `scripts/eval_golden.py` + golden SSE đạt baseline. | `AGENT_TOOLS_PROD_PLAN.md` điều kiện bật `AGENT_TOOL_CALLING_ENABLED` ở production |
| R10 | Không đổi ingestion/Qdrant sync (đợt này không chạm) — các rule ở `PROJECT_ARCHITECTURE.md` §4 giữ nguyên, chỉ ghi nhận để tránh vô tình phá vỡ. | `PROJECT_ARCHITECTURE.md` §4 |

## 3. Hiện trạng đã kiểm chứng (neo cho thiết kế)

### 3.1 Routing một lượt chat (`app/services/chat/stream.py`)

1. ~~Nhánh `simple_rag`~~ — **đã xóa hẳn** (heuristic `should_use_simple_rag` trong `services/chat/simple_rag.py`, runtime flag `SIMPLE_RAG_ENABLED` ở settings/runtime-config/DTO, và các test tương ứng): theo DeepTutor, không routing bằng heuristic theo độ phức tạp câu hỏi — model tự quyết trong protocol của loop (xem 4.2). `DirectRAGFallbackService` vẫn tồn tại cho đường fallback khi lỗi recoverable.
2. Nhánh chính: `AgentLoopRunner` + `StreamBus` + `SACEventAdapter`, `timings.set_execution_mode("sac")` — comment tại chỗ ghi rõ đây là *“the only SaC runtime engine (Phase 4)”* (`stream.py:1902`). `RecoverableAgentError` được map sang `RuntimeError("graph unavailable")` để ăn vào generic handler → `DirectRAGFallbackService` (`fallback_reason` được ghi vào `sac_tasks.context`).
3. Settlement đúng một lần ở mọi lối ra (completed/budget/disconnected/cancelled) qua `outcome.py`; các lệnh blocking đều bọc `asyncio.to_thread` (Phase 0.5).

### 3.2 Hai đường con trong loop (`runtime/loop.py`)

- **Facet fast-path:** khi composite gate thỏa (`AGENT_FAST_PATH_ENABLED && AGENT_TOOLS_ENABLED && AGENT_FACET_PIPELINE_ENABLED && host.finalize_facets callable && facets đã seed`) thì bỏ qua reasoner loop, đi thẳng synthesis (`loop.py:534–545`). Synthesis facet (`finalize_facets`) cũng có fallback về legacy finalizer khi lỗi (`loop.py:672` trở đi).
- **Reasoner loop:** mỗi vòng emit `agent.code started/completed`; `steps/reasoner.py` trích Python vào `_pending_code`, `steps/executor.py` chạy sandbox. Nếu turn không có `_pending_code` nhưng có `_tool_results` (native tool-calling) thì tiếp tục vòng native, không qua sandbox (branch ghi rõ trong code). Đây là cơ chế khiến `agent.code` với `code=""` xuất hiện dù không chạy code thật.

### 3.3 Modes & mount hiện tại

- `AgentMode`: `normal`, `plan`, `deep_research` (enum đã khai báo, chưa có definition). `LoopStrategy`: `agent_loop`, `simple_pipeline` (chưa dùng), `plan_gated_loop`.
- NORMAL hiện tại tự mô tả là *“Default grounded chat loop (search-as-code / facet pipeline)”*, stages gồm `reasoner/executor/execution_validator/observer`, tools có `sandbox.exec`, `approval_gates=()`.
- Mount thực tế do **flags** quyết định, không trực tiếp do mode: `compose_enabled_tools(ToolMountFlags)` (`tools/mount.py`), lắp ráp flags tại `tools/tool_calling.py:391`. `sandbox.exec` mount khi `tool_calling_enabled && sandbox_enabled`.
- PLAN mode đã chứng minh cơ chế gate: `_is_plan_gated`/`_plan_review_gate` trong `loop.py:335–427`, kinds trong `runtime/interaction.py` (`PLAN_REVIEW`, `QUESTION`), chặn giữa planner và retrieval.
- `ModeSnapshot` là bản đông băng theo run (`modes/contract.py`, §3.6); `to_dict()` thêm khóa mới phải kiểm tra tests so khớp dict.

### 3.4 Commands

`COMMAND_REGISTRY` (`services/agent/commands.py`): `explain/compare/find/table` (available, chị inject `instruction` vào compose) + `goal/plan/browser/debug/terminal` (beta, `available=False`). `CommandDefinition` hiện chưa có field `mode`. Frontend đã có sẵn mode pill + slash popup và payload `chat/stream` đã mang field `mode`.

### 3.5 Settings & runtime flags

- Defaults trong `settings.py`: `AGENT_TOOL_CALLING_ENABLED=False`, `AGENT_FACET_PIPELINE_ENABLED=False` (`.env` dev hiện bật cả hai).
- Runtime booleans qua `get_runtime_bool` (DB-backed): `AGENT_TOOLS_ENABLED` (default `True` — đường rollback `ToolHost→NodeHost`), `AGENT_FACET_PIPELINE_ENABLED`, `AGENT_FAST_PATH_ENABLED`, `SIMPLE_RAG_ENABLED` (tất cả default `False` tại call site).

## 4. Thiết kế đích

### 4.1 Capability = ModeDefinition (mô hình DeepTutor orchestrator, bản RAGFlash)

Thay vì một loop ôm tất cả, mỗi mode là một capability khai báo đủ: stages, tools, loop strategy, budget, approval gates, fallback route (field `fallback_route` đã có sẵn trong `ModeDefinition` nhưng chưa dùng — plan này dùng thật). Routing diễn ra **một lần ở đầu turn** trong `stream.py` (tương ứng `ChatOrchestrator` của DeepTutor), loop bên dưới là hạ tầng dùng chung (`StreamBus`, cancellation, usage accounting, settlement).

| Mode | Chiến lược | Stages chính | Mount `sandbox.exec` | Approval | Fallback |
|------|-----------|--------------|----------------------|----------|----------|
| `normal` (mới) | `SIMPLE_PIPELINE` | planner (seed facets+memory) → finalize_facets → citation_validator → memory_extractor | **Không** | — | `direct_rag_fallback` khi recoverable |
| `sac` (mới) | `AGENT_LOOP` | Đúng định nghĩa NORMAL hiện tại (planner → reasoner → executor → … → finalizer) | Có | `sandbox_exec` (Đợt 3) | `direct_rag_fallback` |
| `plan` (giữ nguyên) | `PLAN_GATED_LOOP` | Như hiện tại | Có | `plan_review` (đã có) | Như hiện tại |

Quy tắc đặt tên `execution_mode` trong timings/events: **giữ nguyên chuỗi cũ ở Đợt 1–3** (`sac` cho đường native, `simple_rag`, `direct_rag_fallback`) để không vỡ dashboard/golden; việc đổi tên (vd `facet_qa`) chỉ làm ở Đợt 4 kèm cập nhật metrics mapping và tests trong cùng commit.

### 4.2 Routing theo capability (điểm neo: `stream.py`, trước nhánh simple_rag/native hiện tại)

Thứ tự ưu tiên resolve mode cho một turn:

1. `mode` tường minh trong payload (FE pill) — đã có sẵn trường.
2. Slash one-shot: `CommandDefinition.mode` (thêm ở Đợt 1, xem 4.4) — `/sac` → `sac`, `/plan` → `plan` cho turn đó.
3. Session mode đã lưu.
4. Mặc định `normal`.

Nhánh `simple_rag` **đã bị xóa hẳn** (xem 3.1): trong capability NORMAL, model tự quyết qua protocol của loop — trả lời thẳng bằng label terminal mà không gọi retrieval khi không cần, gọi retrieval khi cần — thay vì một heuristic regex đứng trước loop như hiện tại. Đợt 2 chuẩn hóa quyết định này trong protocol; đợt này chỉ xóa nhánh heuristic, không thêm cơ chế quyết định mới. `DirectRAGFallbackService` giữ vai trò đường fallback khi lỗi recoverable.

Mọi mode lạ/không enabled vẫn fail-closed về `normal` qua `ModeRegistry.get` như hiện tại (R8) — kèm log warning sẵn có.

### 4.3 Protocol theo capability (học DeepTutor `LabelProtocol` + repair)

Bản tối giản, tôn trọng R1 (SSE frozen) và R5 (gateway độc quyền retry):

- Mỗi mode khai báo tập stage được phép qua `stages` sẵn có. Loop validate chuyển trạng thái theo snapshot của mode: NORMAL không được vào `reasoner/executor`; vi phạm thì coi là protocol violation.
- **Repair có trần:** output của reasoner không parse được/không đúng protocol (code rỗng khi kỳ vọng code, tool name lạ, JSON hỏng) → tối đa `settings.TOOL_REPAIR_MAX_TURNS` (default 1) lượt repair bằng feedback message vào cùng bước (kế thừa cơ chế `feedback` của `answer.compose_facet`), sau đó **forced finalization** từ evidence đã thu thập. Đây là protocol repair, không phải transport retry (R5).
- **Stuck-loop guard:** `N` turn liên tiếp không có tool result mới **và** không có evidence mới → break sang finalization. Chặn đúng bệnh “agent.code rỗng lặp 3 vòng” đã quan sát.
- Mọi đường ra (thành công, repair hết trần, budget, gate timeout) đều đi qua settlement + outcome hiện có; không thêm terminal event mới (R1).

### 4.4 Mount theo mode (học tool-registry của harness, qua cơ chế sẵn có)

- `ToolMountFlags` (`tools/mount.py`) thêm field `mode_id: str = "normal"` và `allow_sandbox: bool = False` (default đóng — fail-closed, R8).
- `compose_enabled_tools`: `sandbox.exec` chỉ mount khi `allow_sandbox` **và** các điều kiện flag hiện có; NORMAL không bao giờ có `sandbox.exec` trên model-visible surface, bất kể `SANDBOX_ALLOW_LOCAL_SUBPROCESS`.
- Việc lắp flags tại `tools/tool_calling.py` truyền `mode_id`/`allow_sandbox` từ `ModeSnapshot` của run (đọc từ state, không đọc runtime bool rải rác giữa turn — đúng triết lý snapshot đông băng §3.6).
- `model_visible_tools` và `disabled_tools` của người dùng (Slice H) giữ nguyên ngữ nghĩa; mount theo mode chỉ thu hẹp thêm, không nới rộng.

### 4.5 Slash `/sac` và `/plan`

- `CommandDefinition` thêm `mode: str | None = None` (default `None` — tương thích ngược cho mọi entry hiện có).
- Thêm entry `sac` (`available=True`, instruction rỗng hoặc ngắn gọn — mode thay đổi đường chạy chứ không phải template format) và chuyển `plan` thành `available=True` trỏ `mode="plan"` (PLAN mode phía backend đã tồn tại; chỉ là command đang để beta).
- `list_commands()` payload thêm khóa `mode` (tương thích ngược: FE cũ bỏ qua khóa lạ); `resolve_commands` không đổi hành vi lọc available.
- Backend vẫn không parse prefix từ text (R7); FE strip lệnh và gửi `command`/`mode` structured như với `/cite` hiện tại. **Dependency phía FE** (`chatbot-web-fe`) nằm ngoài phạm vi plan backend này, chỉ ghi contract payload tại đây.

### 4.6 Guard cho sandbox (harness `guard`, qua hạ tầng interaction sẵn có)

- `InteractionKind` thêm `SANDBOX_APPROVAL = "sandbox_approval"` trong `runtime/interaction.py`.
- Trong `loop.py`, đặt gate **trước executor step** khi mode snapshot chứa `sandbox_exec` trong `approval_gates` và `_pending_code` không rỗng: tái sử dụng `InteractionBroker` + FE `ApprovalPanel` + timeout/decision vào run-state như `_plan_review_gate` hiện tại.
- Fail-closed: không có broker, hết timeout, hoặc user từ chối → **không chạy code**, degraded sang synthesis bằng evidence đã có (đường degraded sẵn có khi reasoner fail sau khi đã có evidence). Ghi `plan_review_decision`-tương-đương (`sandbox_approval_decision`) vào state để audit/debug.
- PLAN mode giữ gate `plan_review` ở vị trí cũ; hai gate không chồng lấn (plan gate ở đầu turn, sandbox gate ngay trước executor).

### 4.7 Spill (harness `spill`, mở rộng có sẵn)

- Thêm `settings.TOOL_SPILL_THRESHOLD_CHARS` (default giữ nguyên hành vi hiện tại — ngưỡng hiện đang hardcode/ẩn trong pipeline thì lấy đúng giá trị đó làm default, không đổi hành vi ở đợt này).
- Retrieval/tool results vượt ngưỡng thì ghi spill và thay bằng locator trong context (cơ chế `spill.read` + `sdk.read_spill` đã có phía planner prompt); ngưỡng áp dụng thống nhất ở facet pipeline lẫn reasoner loop.
- Compaction phiên dài: **không làm mới trong plan này** — `preparer.py` đã cắt history theo budget; chỉ ghi nhận là điểm neo nếu cần ở đợt sau.

### 4.8 Outcome taxonomy (không đổi SSE)

- `outcome.py`: giữ nguyên 4 hàm settlement hiện có. Bổ sung phân loại nội bộ `completed | degraded | abstained` ghi vào `chat_stream_runs.metadata_` (JSONB sẵn có) và `sac_tasks.context` (cùng JSONB) — **không migration, không đổi shape** `message.done` (R1).
- Metric `record_chat_stream_completed` tách theo `execution_mode` ở Đợt 4 cùng lúc cân nhắc đổi tên chuỗi (4.1).
- “Abstained” chỉ là nhãn nội bộ để đo chất lượng; hành vi hiển thị cho user không đổi trong plan này.

## 5. Các đợt triển khai

### Đợt 0 — Vệ sinh vận hành (không đổi hành vi, làm trước mọi đợt)

- Đặt `PYTHONUTF8=1` cho mọi đường khởi động backend (uvicorn trực tiếp, `poetry run`, scripts dev) để traceback/log tiếng Việt không bị nuốt bởi cp1252.
- Kiểm chứng: gửi một câu hỏi tiếng Việt, đọc được traceback hoàn chỉnh trong log khi có lỗi.
- Ghi nhận ngoài phạm vi: Langfuse local hiện trả `data: []` (chưa có trace) — thuộc cấu hình môi trường, không nằm trong plan này.

### Đợt 1 — Tách mode (trọng tâm)

Phạm vi Tier 5 thuần (không migration — xem §6):

1. `modes/contract.py`: thêm `AgentMode.SAC = "sac"`; (tùy chọn) không thêm field bắt buộc nào vào `ModeDefinition` ở đợt này ngoài việc dùng `fallback_route` sẵn có.
2. `modes/registry.py`: viết lại `_normal_definition()` theo bảng 4.1 (`SIMPLE_PIPELINE`, bỏ `reasoner/executor/execution_validator/observer`, bỏ `sandbox.exec`); thêm `_sac_definition()` giữ nguyên định nghĩa NORMAL cũ; đăng ký cả hai. `deep_research` giữ nguyên chưa đăng ký.
3. `runtime/loop.py`: thêm nhánh dispatch theo `snapshot.loop_strategy`:
   - `SIMPLE_PIPELINE` → planner seed → `finalize_facets` trực tiếp (đường fast-path hiện tại, nhưng điều kiện kích hoạt là **mode** thay vì composite runtime-bool; các runtime flag cũ giữ vai trò kill-switch toàn cục: `AGENT_FAST_PATH_ENABLED=False` hoặc `AGENT_FACET_PIPELINE_ENABLED=False` thì NORMAL rơi về legacy finalizer như hiện nay).
   - `AGENT_LOOP`/`PLAN_GATED_LOOP` → giữ nguyên luồng hiện tại.
4. `tools/mount.py` + `tools/tool_calling.py`: `allow_sandbox` theo mode như 4.4.
5. `services/chat/stream.py`: resolve capability theo 4.2 trước khi vào nhánh native; không còn nhánh heuristic nào (đã xóa, xem 4.2); `execution_mode` giữ nguyên chuỗi cũ.
6. `services/agent/commands.py`: field `mode` + entry `sac`, bật `plan` (4.5).
7. Flag bao toàn bộ đợt: thêm runtime bool `AGENT_CAPABILITY_ROUTING_ENABLED` (default `False`). Tắt flag → NORMAL cũ + routing cũ nguyên vẹn.

Nghiệm thu Đợt 1 (tự động + tay):

- `tests/test_agent_plan_mode.py`, `tests/test_sse_contract_golden.py`: NORMAL mode không còn `agent.code`/`agent.sandbox_output`; SAC mode ra shape event cũ 100% (golden của đường NORMAL cũ chuyển sang khóa cho `sac`).
- Unit: `ModeRegistry.get("sac")` đúng definition; id lạ vẫn fail-closed về NORMAL; `model_visible_tools` của NORMAL không chứa `sandbox.exec` ngay cả khi `SANDBOX_ALLOW_LOCAL_SUBPROCESS=true`.
- `scripts/eval_golden.py` chạy lại đủ 6 câu/37 facet, không regress so baseline trước đợt.
- Smoke tay qua browser: NORMAL trả lời câu factual có trích dẫn; pill/slash chuyển `sac` chạy được đường cũ; `/plan` giữ hành vi duyệt kế hoạch.

Rollback: tắt `AGENT_CAPABILITY_ROUTING_ENABLED`.

### Đợt 2 — Protocol, repair, stuck-guard (học DeepTutor loop)

1. `runtime/loop.py`: validate stage transition theo snapshot của mode; repair turns có trần (`settings.TOOL_REPAIR_MAX_TURNS`, default 1) với feedback vào reasoner step; stuck-loop guard theo 4.3.
2. Chuẩn hóa forced finalization: mọi lối ra từ reasoner loop (max_turns, repair hết trần, gate timeout) đều qua finalizer bằng evidence đã có — mở rộng đường degraded hiện đang chỉ áp dụng khi LLM fail sau khi đã có evidence.
3. Giữ nguyên dispatch song song + sub-trace của tool-calling hiện có (đối chiếu `tool_dispatch.py` của DeepTutor chỉ để kiểm tra không regress, không viết lại).

Nghiệm thu: test mô phỏng reasoner trả `code=""` lặp lại → dừng ở repair trần + finalization, không lặp vô hạn; test chaos (`test_chaos_phase4.py`) và budget accounting (`test_budget_step_accounting.py`, `test_stream_disconnect.py`) xanh.

### Đợt 3 — Guard sandbox + spill (học DeepTutor: sandbox service + pause signal; spill là cơ chế sẵn có của RAGFlash)

1. `runtime/interaction.py`: thêm `SANDBOX_APPROVAL`.
2. `runtime/loop.py`: gate trước executor theo 4.6.
3. `config/settings.py`: `TOOL_SPILL_THRESHOLD_CHARS`; áp ngưỡng tại facet pipeline + reasoner loop theo 4.7.
4. `modes/registry.py`: mode `sac` khai `approval_gates=("sandbox_exec",)` — **sau flag riêng** `SANDBOX_APPROVAL_ENABLED` (default `False`) để bật độc lập với Đợt 1.

Nghiệm thu: test không approval/không broker → executor không chạy, answer vẫn synthesize từ evidence; có approval → chạy như cũ; spill: result dài bị thay bằng locator và `spill.read` đọc lại đúng nội dung.

### Đợt 4 — Outcome taxonomy & telemetry

1. `services/chat/outcome.py`: ghi nhãn `completed/degraded/abstained` vào `metadata_`/`context` theo 4.8 (không migration).
2. Metrics tách theo mode; cân nhắc đổi chuỗi `execution_mode` cho NORMAL mới kèm cập nhật dashboard queries + tests trong cùng đợt (chỉ làm khi đã qua canary Đợt 1).
3. Cập nhật tài liệu liên quan (`docs/plans/AGENT_TOOLS_PROD_PLAN.md` ghi chú trạng thái, `LLM_PROVIDERS.md` nếu chạm route).

### Đợt 5 (tùy chọn, ngoài phạm vi phê duyệt đợt này) — Capability sinh nội dung

Slot cho một mode/capability riêng kiểu `mastery` của DeepTutor (outline → fanout theo heading → một lượt generate có trích dẫn), chỉ kích hoạt khi có yêu cầu sản phẩm. Plan này chỉ chừa chỗ trong routing (4.2), không thiết kế chi tiết.

## 6. Ma trận file thay đổi theo tier (tuân thủ bottom-up, R2)

| Tier | File | Đợt | Ghi chú |
|------|------|-----|---------|
| 1 — Models/Enums | — | — | **Không đổi.** Outcome taxonomy dùng `metadata_`/`context` JSONB sẵn có; `ModeSnapshot` là dataclass, không phải DB model. Không cần Alembic. |
| 2 — Schemas/DTO | (kiểm chứng) `schemas/dto/chat.py`, response của `/chat/commands` | 1 | Payload `chat/stream` đã có `mode`; chỉ thêm khóa `mode` tương thích ngược vào list-commands nếu DTO hiện tại đóng kín. |
| 3 — Repositories | — | — | Không query mới. |
| 4 — Unit of Work | — | — | Không đổi. |
| 5 — Services | `modes/contract.py`, `modes/registry.py`, `tools/mount.py`, `tools/tool_calling.py`, `runtime/loop.py`, `runtime/interaction.py`, `steps/executor.py` (điểm móc gate), `services/agent/commands.py`, `services/chat/stream.py`, `services/chat/outcome.py` (Đợt 4), `config/settings.py` (ngưỡng spill/repair) | 1–4 | Mọi service public mới/sửa gắn `@service_boundary`; khối đọc runtime bool gom về snapshot đầu run, không đọc rải rác giữa turn. |
| 6 — API | — (không endpoint mới) | — | Chỉ mở rộng payload tương thích ngược của endpoint sẵn có. |

Dependency phía frontend (`chatbot-web-fe`): pill mode thêm lựa chọn `sac`, slash `/sac` + `/plan` dùng payload `mode` — làm ở repo FE khi backend canary đạt, không nằm trong plan này nhưng là điều kiện nghiệm thu tay cuối.

## 7. Rollout & rollback

- Mọi đợt sau một runtime flag qua `get_runtime_bool` (cơ chế sẵn có, lưu DB): `AGENT_CAPABILITY_ROUTING_ENABLED` (Đợt 1), `SANDBOX_APPROVAL_ENABLED` (Đợt 3). Default `False` (R9).
- Thứ tự bật: eval golden + golden SSE xanh → smoke browser 3 mode (normal/sac/plan) → bật cho traffic thật → theo dõi `llm_usage_calls` + outcome taxonomy (Đợt 4) ít nhất một chu kỳ dùng thật trước khi tính chuyện bỏ đường cũ.
- Rollback từng đợt = tắt flag tương ứng; không có thay đổi schema nào để rollback. Đường lui cuối cùng vẫn là `AGENT_TOOLS_ENABLED=false` như hiện tại.

## 8. Kế hoạch kiểm thử

- **Unit/contract (code có sẵn, mở rộng kỳ vọng):** `test_agent_plan_mode.py` (snapshot/mode), `test_sse_contract_golden.py` (shape theo mode), `test_native_vs_golden.py` + parity (SAC ≈ NORMAL cũ), `test_facet_grouping.py`, `test_citation_mode.py`, `test_budget_step_accounting.py`, `test_stream_disconnect.py`, `test_chaos_phase4.py`, `test_tool_capability_gate.py`, `test_agent_commands.py` (thêm case `/sac` map mode).
- **Eval:** `scripts/eval_golden.py` trước/sau từng đợt; tiêu chí: không mất facet nào đã đạt.
- **Smoke tay bắt buộc trước khi lật flag:** gửi câu factual tiếng Việt (trích dẫn đúng), câu đếm/toàn tài liệu ở mode `sac`, duyệt/không duyệt ở mode `plan`, từ chối approval ở `sac` (Đợt 3) — quan sát `chat_stream_events` + `llm_usage_calls` trong DB, không chỉ nhìn UI.
- **Perf ghi nhận:** độ trễ NORMAL (p50 lượt đơn giản) không tệ hơn fast-path hiện tại; SAC mode không đổi ngân sách token ngoài repair turns có trần.

## 9. Rủi ro chính và giảm thiểu

| Rủi ro | Giảm thiểu |
|--------|-----------|
| Mode id lạ âm thầm rơi về NORMAL mới (simple) thay vì đường cũ, user tưởng đang chạy SAC | Giữ log warning sẵn có của `ModeRegistry.get`; FE chỉ gửi id từ registry; ghi `mode_id` vào `sac_tasks.context` mọi run để truy vết |
| `ModeSnapshot.to_dict()` thêm khóa làm vỡ tests so khớp exact | Thêm khóa dạng optional và cập nhật kỳ vọng test trong cùng đợt; chạy toàn bộ test liên quan mode trước khi bật flag |
| Hai định nghĩa NORMAL (cũ/mới) cùng tồn tại trong thời gian canary gây nhầm lẫn debug | Một flag duy nhất bao toàn bộ Đợt 1; `execution_mode` giữ nguyên chuỗi cũ đến Đợt 4 |
| Mount theo mode vô tình chặn tool mà pipeline nội bộ cần | `compose_enabled_tools` đã tách pipeline-only khỏi model-visible; NORMAL vẫn mount pipeline tools của facet qua host như hiện nay — chỉ `sandbox.exec` bị rút khỏi model surface |
| Approval gate treo turn khi user không phản hồi | Timeout sẵn có của interaction (kế thừa plan gate) + fail-closed sang synthesis; trần nằm trong `InteractionRequest.expires_at` hiện hữu |
| Repair turns làm tăng chi phí/thời gian | Trần cứng `TOOL_REPAIR_MAX_TURNS` + tính vào budget profile của mode như một step bình thường |

## 10. Ngoài phạm vi

- Bê nguyên Cordis/plugin framework của deepseek-harness, PTC tool protocol, subagent/team machinery.
- Viết lại tool dispatch song song (đã có, chỉ đối chiếu).
- Capability sinh trắc nghiệm/nội dung chi tiết (Đợt 5, chờ yêu cầu sản phẩm).
- Thay đổi FE beyond contract payload ở §6; đổi tên `execution_mode` trước Đợt 4; mọi migration DB.
- Sửa lỗi resolver chọn key BYOK mới nhất và cấu hình Langfuse — ghi nhận là việc vận hành độc lập, không chặn plan này (trừ Đợt 0 về encoding log).

## Phụ lục — Ánh xạ pattern tham chiếu → điểm neo trong RAGFlash

| Pattern | Nguồn | Điểm neo |
|---------|-------|----------|
| Orchestrator route theo capability registry | DeepTutor `runtime/orchestrator.py` | Resolve capability ở đầu turn trong `stream.py` (4.2) |
| Label protocol + validate/repair + forced finalization | DeepTutor `runtime/agentic/loop.py` (`LabelProtocol`, `LoopHost`) | Validate theo `stages` của mode + repair có trần trong `loop.py` (4.3, Đợt 2) |
| Tool dispatch song song + sub-trace + pause/terminate | DeepTutor `runtime/agentic/tool_dispatch.py` | Đã có tương đương (`execute_batch`, StreamBus) — chỉ đối chiếu, không viết lại (Đợt 2) |
| Approval gate trước tool nguy hiểm | DeepTutor `services/sandbox` + pause signal trong `tool_dispatch.py` (triết lý approval gate của harness chỉ tham chiếu) | `SANDBOX_APPROVAL` trước executor, kế thừa `plan_review` (4.6, Đợt 3) |
| Spill/compaction chính sách context | Cơ chế `spill.read` sẵn có của RAGFlash (chỉ chuẩn hóa ngưỡng) | Ngưỡng settings (4.7, Đợt 3); compaction hoãn |
| Loop mỏng “call model → run tools → repeat”, intelligence ở host | deepseek-harness `packages/core/agent-loop` | Triết lý cho `AgentLoopRunner` dùng chung mọi mode (4.1), không bê framework |
