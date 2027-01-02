# 10 — Agent Runtime (Loop, Cancellation, Bus, Budget, Telemetry)

> Bộ máy chạy agent: nhận `AgentRunState` từ [09](09-chat-sessions-streaming.md), phân nhánh theo loop-strategy của mode ([11](11-agent-modes.md)), phát sự kiện lên stream bus, quản lý huỷ/timeout, tương tác chờ người dùng (ask_user, duyệt sandbox — `plan_review` qua broker là legacy; plan trình bày/duyệt theo flow bền ở mục 3), ghi telemetry/budget/audit của lượt chạy.
> ← INDEX: [README.md](README.md)

## 1. Việc của node này

- Node này **làm**: dispatch 3 chiến lược chạy (`FREE_LOOP`, `PLAN_GATED_LOOP`, pipeline thường), trình bày plan bền theo phiên (không treo broker — xem mục 3) và cổng duyệt sandbox, điều phối steps ([13](13-agent-steps.md)) và tool host ([14](14-agent-tools.md)), stream bus nội bộ, cancellation theo tổng timeout/rate-limit, ngân sách run theo gói, ghi trace/span + tool-call audit.
- Node này **không làm**: nội dung từng step/tool (ở [13](13-agent-steps.md)/[14](14-agent-tools.md)); việc chuẩn bị lượt và persist kết quả (ở [09](09-chat-sessions-streaming.md)).

## 2. File chính

| File | Vai trò | Entry quan trọng |
|---|---|---|
| `app/services/agent/runtime/loop.py` | **Dispatcher trung tâm**: resolve mode → rẽ nhánh free-loop / search+synthesis / trình bày plan bền theo phiên / sandbox-gate → memory extraction cuối | `AgentLoopRunner.run`, `_dispatch_run`, `_present_plan_document`, `_sandbox_approval_gate` |
| `app/services/agent/runtime/loop_context.py` | Host glue: `AgentHost`/`NodeHost` nối steps với loop, lỗi phân loại recoverable/terminal, snapshot draft | `AgentHost`, `RecoverableAgentError`, `TerminalAgentError` |
| `app/services/agent/runtime/state.py` | Trạng thái một lượt chạy: identity, hội thoại, bằng chứng, synthesis, metrics | `AgentRunState`, `RunIdentity`, `SynthesisState` |
| `app/services/agent/runtime/free_loop_runner.py` | FREE_LOOP (mode chat): model tự chọn tool vòng lặp với gateway native tools | `run_free_loop` |
| `app/services/agent/runtime/free_loop_native.py` | Logic native tool-calling của free loop: lọc tool theo policy, thực thi actions, settlement | `execute_free_loop_actions`, `filter_free_loop_tools` |
| `app/services/agent/runtime/grounded_loop_runner.py` | Hai pha grounded: `search_loop` (thu thập bằng chứng) → `synthesis_loop` (tổng hợp có kiểm chứng) | `search_loop`, `synthesis_loop` |
| `app/services/agent/runtime/cancellation.py` | Huỷ lượt: tổng timeout, lý do huỷ, controller dùng chung stream/loop | `CancellationController`, `StreamCancelled` |
| `app/services/agent/runtime/stream_bus.py` | Bus sự kiện trong lượt: producer (loop/tools) → consumer (SSE của [09](09-chat-sessions-streaming.md)) | `StreamBus`, `AgentEvent` |
| `app/services/agent/runtime/stream_state.py` | Trạng thái stream trên Redis (đồng bộ đa worker) | `RedisStreamStateManager` |
| `app/services/agent/runtime/sse_adapter.py` | Dịch event nội bộ → payload SSE đối ngoại (`SACEventAdapter`, sanitize, giữ citation marker) | `SACEventAdapter` |
| `app/services/agent/runtime/sse_payloads.py` | Dựng payload retrieval/citation công khai từ hits | `retrieval_event_payload`, `public_evidence_citations` |
| `app/services/agent/runtime/interaction.py` | Broker chờ người dùng trả lời: ask_user, sandbox approval (tạo request, chờ answer qua API [09](09-chat-sessions-streaming.md), pause/resume deadline); kind `plan_review` là legacy — broker không cònขับ flow trình bày/duyệt plan (xem mục 3). Redis lỗi được đánh dấu unavailable theo cooldown 30s (theo identity của client) để các thao tác Redis chết không chặn lượt bằng chuỗi retry nối tiếp; in-process pending/event vẫn hoạt động khi Redis vắng mặt | `InteractionBroker`, `get_interaction_broker`, `InteractionKind` |
| `app/services/agent/runtime/db.py` | **Ranh giới thread DB**: chạy blocking SQLAlchemy trong worker thread, session riêng mỗi task, timeout + metrics — mọi code async chạm DB đều qua đây | `run_db_task` |
| `app/services/agent/runtime/spill.py` | Spill output lớn xuống đĩa theo run (locator `SpillRef`) để tool đọc theo lát | `SpillStore`, `SpillRef` |
| `app/services/agent/runtime/telemetry.py` | Ghi trace/span của lượt (DB + Langfuse qua [18](18-observability-audit.md)), sanitize snippet | `TelemetryRecorder`, `SpanRecord` |
| `app/services/agent/budget_service.py` | Ngân sách: ghi usage theo task/user/ngày vào Redis, chặn khi vượt trần gói ([01](01-bootstrap-config.md) `plans.py`) | `record_task_usage_async`, `mark_task_budget_exceeded` |
| `app/services/agent/evidence_registry.py` | Đăng ký bằng chứng thu thập trong lượt để finalize kiểm chứng | `EvidenceRegistry`, `hit_key` |
| `app/services/agent/facet_tracker.py` | Theo dõi tiến độ từng facet (hạng mục) của kế hoạch trả lời | `FacetTracker`, `FacetState` |
| `app/services/agent/task_artifact_service.py` | Lưu/xuống file kết quả của task (artifact) kèm giới hạn dung lượng/số lượng | `TaskArtifactService` |
| `app/services/agent/tool_call_audit.py` | Audit mọi lần gọi tool (bắt đầu/kết thúc) cho truy vết | `ToolCallAuditService` |
| `app/services/agent/sandbox_slot_limiter.py` | Giới hạn đồng thời sandbox theo user + toàn cục (Redis slot có TTL) | `SandboxSlotLimiter` |
| `app/api/controllers/task_artifacts.py` | `GET /{artifact_id}/download` | `download_artifact` |
| `app/models/agent_tool_call.py` | Bảng `agent_tool_calls` | `AgentToolCall` |
| `app/models/task_artifact.py` | Bảng `task_artifacts` | `TaskArtifact` |
| `app/repositories/agent_tool_call.py` / `task_artifact.py` | Repository audit/artifact | `AgentToolCallRepository`, `TaskArtifactRepository` |
| `app/schemas/dto/agent_tool_call.py` | DTO audit tool-call | `AgentToolCallResponseDTO` |

File khởi tạo package: `app/services/agent/runtime/__init__.py`; repository artifact: `app/repositories/task_artifact.py` (ở bảng trên ghi gộp với agent_tool_call).

## 3. Flow dispatch (`loop.py:_dispatch_run`)

```
resolve mode snapshot (ModeRouter, nếu AGENT_TOOLS_ENABLED)
├─ FREE_LOOP (mode chat)        → run_free_loop (model tự gọi tool) → run.completed
└─ còn lại:
   search_loop (grounded: planner → facet pipeline thu bằng chứng qua steps/tools của 13/14)
   ├─ PLAN_GATED_LOOP → _present_plan_document: lưu plan document xuống session + journal events → memory extraction (turn summary từ goal + brief) → run.completed (không treo broker)
   └─ synthesis_loop (finalizer + citation validator qua NodeHost)
      → memory_extraction_step (15)
      → run.completed {validated}
```

- Plan presentation (persistent flow, không qua broker): `PLAN_GATED_LOOP` chạy planner trong `search_loop`, rồi `_present_plan_document` dựng `build_plan_document` ([11](11-agent-modes.md) `plan.py`), lưu plan document xuống metadata của phiên (revision/goal/title) và ghi journal `session_events` — gồm `loop.stage` cho planner (`facets`/`source`) và cho node đặt tên (`stage=plan_title`, `source=llm|reused|fallback`; `loop.model_request`/`loop.round` chỉ khi title thật sự gọi LLM) trước `plan.presented` kèm toàn văn. Lượt kết thúc tại brief ngắn (`plan_presented`) sau khi chạy memory extraction như đường thường (một turn-summary thật từ goal + brief vì lượt plan không có search turns); người dùng duyệt bằng `POST /chat-sessions/{id}/plan/approve` (ở [09](09-chat-sessions-streaming.md) `chat_session.py`) để lượt grounded kế tiếp thực thi. Kind tương tác `plan_review` của `InteractionBroker` là legacy, không còn được flow này dùng.
- Sandbox gate: mode có `approval_gates` chứa `sandbox_exec` (mode `sac`) phải được duyệt trước khi chạy code trong [17](17-guardrails-sandbox.md).

## 4. Hợp đồng sự kiện

Loop phát `AgentEvent` lên `StreamBus`: `message.delta`, `run.completed`, retrieval previews... [09](09-chat-sessions-streaming.md) dịch sang SSE và ghi journal. Payload công khai luôn qua `sse_adapter`/`sse_payloads` (sanitize + redact) — **không** phát payload thô từ tool lên client.

## 5. Invariants / gotchas

- **`run_db_task` là luật**: session SQLAlchemy đồng bộ không được dùng trong event loop, không được truyền session/ORM object qua biên thread — chỉ plain data (id/dict/DTO). Mọi service async chạm DB (memory, telemetry, budget) đều phải qua đây.
- Huỷ lượt chạy theo `CancellationController` + tổng timeout của stream ([09](09-chat-sessions-streaming.md) `CHAT_STREAM_TOTAL_TIMEOUT_SECONDS`): step/tool dài phải kiểm tra token huỷ, nếu không sẽ chạy ngầm tới khi hết budget.
- Budget ghi dạng cộng dồn vào Redis theo ngày/task: ghi usage **trước** khi chặn là lỗi kinh điển — thứ tự trong `budget_service` là chặn theo số đã ghi + ước lượng của lần gọi hiện tại.
- Telemetry/audit là best-effort: lỗi ghi trace không được làm hỏng lượt trả lời.

## 6. Liên kết graph

- **Upstream**: [09](09-chat-sessions-streaming.md) `stream_runner` tạo runner; [16](16-sac-sdk-runner.md) dùng chung bus/telemetry qua SDK ops.
- **Downstream**: [11](11-agent-modes.md) snapshot; [13](13-agent-steps.md) steps qua `NodeHost`; [14](14-agent-tools.md) tool host; [15](15-memory.md) extraction; [17](17-guardrails-sandbox.md) sandbox gate; [18](18-observability-audit.md) metrics/tracing; [19](19-data-layer.md) models audit/artifact.

## 7. Test liên quan

`tests/test_agent_graph.py`, `tests/test_agent_mode_wiring.py`, `tests/test_native_loop.py`, `tests/test_native_loop_continuation.py`, `tests/test_react_nodes.py`, `tests/test_cancellation_controller.py`, `tests/test_budget_step_accounting.py`, `tests/test_async_db_hot_path.py`, `tests/test_telemetry_recorder.py`, `tests/test_tool_token_audit.py`, `tests/test_agent_tool_call_audit.py`
