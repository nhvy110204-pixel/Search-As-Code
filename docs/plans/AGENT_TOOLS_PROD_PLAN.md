# Kế Hoạch Tái Cấu Trúc Agent Tools cho RAGFlash — Hybrid DeepTutor × deepseek-harness

> Tài liệu kế hoạch kỹ thuật để tách luồng Search-as-Code (SaC) của RAGFlash thành các **tool nhỏ có hợp đồng rõ ràng** được gắn vào `AgentLoopRunner` qua một registry — theo pattern của DeepTutor (tool protocol + registry + mount policy + capability) và deepseek-harness (pipeline pre/post-execute, timeout khai báo, spill/compaction dạng policy, tool-call được ghi nhật ký). Hai nguồn bổ sung cho nhau; phần nào RAGFlash phải tự thiết kế được ghi rõ.
>
> **Trạng thái triển khai (2026-12-15, đợt T0→T1→T3→T2→T4):** T0 hợp đồng/registry/batch/mount/mode + T1 catalog truy xuất qua registry (planner recall qua `memory.recall_context`, fallback đường cũ) + T3 facet pipeline/EvidenceRegistry/FacetTracker sau cờ + T2 reasoner tool-calling sau cờ riêng đã landing trong code. Mặc định: `AGENT_TOOLS_ENABLED=True`, `AGENT_TOOL_CALLING_ENABLED=False`, `AGENT_FACET_PIPELINE_ENABLED=False`, `AGENT_MODES_ENABLED=["normal"]`. Lưu ý T2: `LLMGateway` chưa có đường gửi `tools=` (adapter chỉ chuẩn hoá `tool_calls` đọc vào) nên đợt này dùng giao thức JSON-action tối thiểu sau cờ; `sandbox.exec` giữ là lựa chọn model-callable. Golden SSE và các suite liên quan pass tại thời điểm landing (chi tiết trong báo cáo đợt triển khai).
>
> **Trạng thái T2 — native tool-calling ở gateway (2026-12-15, đợt nối gateway):** `PreparedLLMCall.tools` (form chuẩn duy nhất: schema OpenAI function do `ToolDefinition.openai_schema()` sinh) được `LLMGateway.prepare_call`/`prepare_gateway_call` nhận và truyền xuống adapter; retry/fallback/key-rotation không làm mất tools (`with_route` giữ nguyên qua `replace`, cổng năng lực kiểm lại theo từng route thử). Ba adapter đều hỗ trợ gửi + đọc: OpenAI-compat gửi `tools` nguyên form chuẩn; Anthropic dịch tại adapter thành `{name, description, input_schema}` (bỏ `$schema`); Google dịch thành `tools=[{"function_declarations": [{name, description, parameters}]}]` (bỏ `$schema`). Cả ba **gom các mảnh stream và chỉ phát tool-call hoàn chỉnh ở chunk kết thúc kèm `finish_reason`** dưới dạng chuẩn `{index, id, name, arguments}` (`arguments` là chuỗi JSON cho call hợp lệ; JSON hỏng/non-object phát `{"_raw": ...}` để tầng trên validate và báo lỗi theo từng call, không nuốt call); Anthropic map nhãn dừng `tool_use → tool_calls`. Cổng năng lực: `catalog.supports_tool_calling(provider, model)` theo khuôn `supported_reasoning_efforts` (mặc định True cho họ chat OpenAI-compat/Anthropic/Google; False cho `deepseek-reasoner`/embedding/provider lạ) — gateway loại tools ở `prepare_call` và kiểm lại trên từng route fallback thay vì gửi payload sẽ bị 400. `tool_calling.py` truyền schemas qua đường chuẩn bị trên, ưu tiên native `tool_calls`, và **giữ nguyên fallback parse JSON-action từ văn bản** (kể cả chỉ dẫn trong prompt) khi provider không phát native call. Điều kiện bật `AGENT_TOOL_CALLING_ENABLED` ở production: vẫn mặc định `False`; chỉ bật theo từng đợt canary sau khi route platform/BYOK thực tế đang dùng thuộc diện hỗ trợ ở trên (kiểm chứng qua audit `agent_tool_calls` + golden SSE), các route còn lại tự rơi về JSON-action/sandbox như cũ. **Wire name (đã kiểm chứng sống trên browser):** mọi provider chỉ chấp nhận tên hàm khớp `^[A-Za-z0-9_-]+$` nên tên catalog dạng chấm (vd `retrieval.fanout`) được phát dưới dạng wire (`retrieval_fanout`) tại `ToolDefinition.wire_name`, gateway chuẩn hoá phòng thủ thêm một lớp, và `tool_calling`/registry phân giải ngược về tên chuẩn khi thực thi + audit — JSON-action vẫn chấp nhận cả hai dạng tên.
>
> **Trạng thái P0 (2026-12-15, sau đợt nối gateway):** (1) Bộ chấm điểm tự động golden (`scripts/eval_golden.py` + `tests/eval_golden/questions.json`, 6 câu/37 facet, chấm theo facet bằng regex bỏ dấu + marker trích dẫn; chạy sống câu 2b đạt 8/8 facet sau khi sửa hồi quy mục 3). (2) Gom facet số học: `facet.plan` điền `group_id` cho các hạng mục phân bổ cùng một tổng → pipeline gộp thành một facet tại compose; lớp lưới `numeric_consistency` (thuần code) sửa draft vi phạm tổng đúng một lần. (3) Vòng lặp tool-result gốc: adapter gửi assistant `tool_calls` + tin nhắn `tool` đúng chuẩn từng hãng (OpenAI `tool`/`tool_call_id`, Anthropic khối `tool_result` gộp trong một user message, Google `function_response`); consumer thực thi đa native call một lượt qua `execute_batch` (sandbox luôn rào chắn), bỏ đổ schemas vào prompt khi native khả dụng. Hồi quy đã bắt và sửa ngay trong đợt: đường native thuần không còn qua sandbox executor nên pipeline phải tự xuất `selected_evidence` để tầng dựng trích dẫn khớp được (nếu không mọi đáp án bị chặn dạng orphan citations). Còn thiếu để vòng lặp native thật sự đa lượt: loop phải tiếp tục khi có `_tool_results` thay vì dừng ở `_pending_code=None`, và replay cặp tool-call/tool-result vào lần gọi gateway kế. (4) Cổng năng lực theo model (`bge-*` vào danh sách loại) + tự dò route: route bị từ chối tham số `tools` tự thử lại plain call trong lượt và bị nhớ theo (provider, model, base_url) cho các lượt sau. Toàn bộ suite liên quan: 222 passed. Cờ `AGENT_TOOL_CALLING_ENABLED`/`AGENT_FACET_PIPELINE_ENABLED` trong settings vẫn mặc định `False` — canary bằng bộ eval trước khi lật mặc định.
>
> **Trạng thái (2026-12-15): bảng `agent_tool_calls` đã làm luôn** — model `app/models/agent_tool_call.py`, DTO `app/schemas/dto/agent_tool_call.py`, repository + đăng ký UnitOfWork, writer fail-safe `app/services/agent/tool_call_audit.py` (record_start/settle qua `run_db_task`, summary có chặn dung lượng), migration `b3c4d5e6f7a8` đã áp lên DB dev và kiểm chứng downgrade→upgrade; test `tests/test_agent_tool_call_audit.py` pass. Ba quyết định ở §11 đã chốt; mục chạy song song bổ sung ở §3.5; khung mở rộng đa-mode bổ sung ở §3.6 (hiện tại backend chưa có khái niệm mode — "Plan mode" trên UI mới là trạng thái phía client, backend chưa nhận).

> **Nguồn đối chiếu trực tiếp trong workspace:**
> - **RAGFlash hiện tại (`backend/`):** `AgentLoopRunner` + `NodeHost` (`app/services/agent/runtime/loop.py`) với 8 step (planner → reasoner → executor → execution_validator → observer → finalizer ⇄ citation_validator → memory_extractor); SDK hai đường tách biệt (`app/sdk/__init__.py` chọn local service-backed hoặc `runner_client_sdk.py` khi có `SAC_SDK_URL`, cộng endpoint nội bộ ở `app/api/controllers/internal_sdk.py`); `LLMGateway` (`app/services/llm/gateway.py`); `SpillStore` + `sdk.read_spill` (M0 memory); `MemoryService.recall_context` (M1/M2); bộ lọc bảng nguyên tử + per-cell rescue, best-draft retention, routing exhaustive→SaC (P0/P1 vừa triển khai).
> - **DeepTutor (`DeepTutor/deeptutor/`):** `core/tool_protocol.py` (`BaseTool`, `ToolDefinition`/`ToolParameter` → OpenAI schema, `ToolResult` chuẩn hoá), `runtime/registry/tool_registry.py` (registry tiến trình, nạp lười builtin qua spec, plugin qua entry-point), `agents/_shared/tool_composition.py` (chính sách gắn tool theo lượt: toggle của người dùng + `ToolMountFlags` theo ngữ cảnh), `agents/loop/native_adapter.py` (chặn tool không được phép trong lượt, chuẩn hoá bí danh, tiêm kwargs phía máy chủ rồi mới `registry.execute`), capability registry + orchestrator điều phối lượt.
> - **deepseek-harness (`deepseek-harness/packages/`):** plugin Cordis (`name`/`inject`/`Config`/`apply`, đăng ký là effect có disposer), `core/tools` (ToolsService + pipeline: tra định nghĩa theo scope/ToolStep → kiểm schema → approval/guard → wrapper `tools/execute` → dispatch với tín hiệu huỷ hợp nhất → waterfall `tools/post-execute` có thể thay nội dung/chặn kèm phản hồi), plugin `tool-web` (tool gắn timeout khai báo vào định nghĩa, chỉ hiển thị khi provider sẵn sàng theo route), `spill-policy` (chính sách hậu thực thi cắt output kèm con trỏ đọc lại), `compaction/*` (nén/giữ cặp call-result).

---

## 1. Vì sao phải làm: bằng chứng từ đợt test browser (2026-12-15)

Bộ 5 câu liên tài liệu (2 PDF: Quy chế Nghỉ phép × Quy định Chấm công) cho thấy hạ tầng truy xuất/memory/routing đã thông (Câu 1 đạt, Câu 4 memory xuyên phiên đạt, câu đếm điều đạt sau sửa shape), nhưng luồng agent **nguyên khối model-viết-code + finalizer-một-lượt + verifier-một-lượt** còn các lỗi lớp kiến trúc:

| # | Lỗi quan sát được | Nguyên nhân lớp kiến trúc |
|---|---|---|
| 1 | Model `await` nhầm hàm SDK đồng bộ ×3 turn; đoán sai khóa trả về (`coverage_score`, `level`, `score`) | Model viết code tự do gọi SDK với shape phải tự nhớ; không có hợp đồng tham số/kết quả ép buộc ở biên gọi |
| 2 | Câu đa khía cạnh mất facet (Câu 2/3/5): hàng bảng không trích dẫn bị loại cả hàng, vòng tự-sửa gộp hàng làm sai số liệu | Soạn đáp án + chấm hỗ trợ là hai khâu nguyên khối theo cả câu trả lời; không có trạng thái theo từng khía cạnh để truy/khôi phục cục bộ |
| 3 | Marker `[7]`/`[8]` bị loại oan dù bằng chứng đã xác thực vật lý | Số thứ tự bằng chứng qua nhiều lượt truy xuất được cấp rời rạc ở nhiều nơi, không có một registry bằng chứng duy nhất trong run |
| 4 | Không quan sát được tool nào chạy bao lâu/lỗi gì ở tầng trung gian | Sandbox là hộp đen: chỉ thấy stdout/stderr tổng; không có span/metric theo từng thao tác truy xuất |
| 5 | Muốn thêm một bước kiểm tra/chính sách mới phải sửa rải rác trong step | Không có điểm gắn hậu-thực-thi tập trung như waterfall của harness |

Các vá hôm trước (strip-await, prompt shape, per-cell rescue lúc lọc, best-draft) là giảm triệu chứng đúng chỗ nhưng bản chất vẫn là vá quanh khối code tự do. Kế hoạch này xử lý tận gốc bằng cách đưa thao tác truy xuất/quét/chấm về các tool có hợp đồng, do loop điều phối.

## 2. Quyết định kiến trúc: hybrid DeepTutor × harness

| Khía cạnh | Mượn DeepTutor | Mượn deepseek-harness | Tự thiết kế cho RAGFlash |
|---|---|---|---|
| Hợp đồng tool | `ToolDefinition`/`ToolParameter` sinh OpenAI schema; `ToolResult` chuẩn hoá (`content`, `sources`, `metadata`, `success`) | Schema kiểm chứng ở biên gọi; timeout khai báo trong định nghĩa để policy thực thi | Định nghĩa tool bằng Pydantic args model (biên kiểm chứng của RAGFlash) + `ToolContext` máy chủ |
| Đăng ký & vòng đời | Registry tiến trình, builtin nạp lười qua spec | Đăng ký là effect có disposer, theo scope agent/session | Registry trong tiến trình API (không plugin động ở đợt đầu), đăng ký lúc khởi tạo host; tool tắt/bật bằng settings (điểm chèn tương đương unload) |
| Gắn tool vào lượt | `compose_enabled_tools(toggles, ToolMountFlags)` hàm thuần; chặn tool không được phép | Định nghĩa theo scope + ToolStep snapshot mỗi bước model | Hàm thuần `compose_enabled_tools(flags)` trong `runtime/`; cờ từ prepared run (có tài liệu, có memory, có spill, exhaustive…) |
| Tiêm ngữ cảnh máy chủ | `_augment_tool_kwargs` + tước khóa `_` do model gửi | Scope theo agent/session ở tầng registry | `ToolContext` dựng từ `PreparedChatStream` (user, project, run/task id, thư mục bằng chứng, phím đã giải mã, tín hiệu huỷ) — model không khai báo được |
| Thực thi & chính sách quanh lần gọi | Adapter kiểm tra thuộc danh sách lượt rồi `registry.execute` | Pipeline: pre-execute (chặn kèm phản hồi) → execute wrappers → dispatch với tín hiệu huỷ hợp nhất → post-execute waterfall (thay nội dung/chặn/thêm ngữ cảnh) | Chuỗi middleware tối giản trong registry: tiền kiểm phạm vi + ngân sách → chạy có timeout theo khai báo → hậu xử lý (spill output lớn, cắt theo token budget) |
| Kết quả & nhật ký | `ToolResult.sources` phát sự kiện nguồn riêng | Tool call được ghi nhật ký phiên; model-visible ⟺ logged | Mọi lần gọi ghi Trace/Span + bản ghi trong run state (đối chiếu bằng chứng), phát qua StreamBus bằng các event công khai hiện có ở giai đoạn đầu |
| Hai chế độ gọi | Tool do model chọn (chat loop) + capability (pipeline hệ thống sở hữu lượt) | ToolStep snapshot theo từng bước model | **Hai chế độ tường minh**: `PIPELINE` (loop gọi trực tiếp, cho bước xác định) và `MODEL_CALLABLE` (mở cho reasoner qua function-calling, cho khám phá linh hoạt). Sandbox giữ nguyên vai trò lối thoát |
| Tầng mode/capability | Capability manifest + catalog nạp lười + registry theo loại; orchestrator chuẩn hoá ngữ cảnh rồi định tuyến tới capability; composition exclusive (mode chuyên biệt sở hữu bề mặt tool) vs additive (mode mặc định dùng chung bề mặt chat) | Agent preset là khai báo dạng bundle patch (id/tên/mô tả/thứ tự + danh sách plugin kèm cấu hình từng plugin, kể cả tắt theo điều kiện); profile xếp lớp patch theo thứ tự; phiên giữ bản thiết lập lúc khởi tạo; thay đổi ngữ cảnh chạy là snapshot thay thế tường minh | **ModeDefinition + ModeRegistry + ModeRouter** (§3.6): một hạ tầng tool dùng chung, mỗi mode là một cấu hình điều phối (trình tự bước + danh sách tool + ngân sách + cổng duyệt) đóng băng thành snapshot cho từng lượt |

Nguyên tắc xuyên suốt mượn từ cả hai: **định nghĩa càng gần nơi thực thi càng tốt** (DeepTutor: schema phát sinh từ chính lớp tool; harness: plugin sở hữu schema + giới hạn + trình bày của mình), và **chính sách nào cũng là một lớp bọc quanh lần gọi**, không chèn logic vào thân tool (spill của harness nằm ở post-execute, không nằm trong web_fetch).

## 3. Kiến trúc đích trong RAGFlash

```
Tier 6  app/api/controllers/internal_sdk.py (chỉ còn: endpoint read-spill + sandbox runner bridge; tool nội bộ không phơi HTTP mới)
  │
Tier 5  app/services/agent/
  ├── tools/                              [MỚI] Hợp đồng + registry + catalog
  │     ├── contract.py                   ToolDefinition, ToolContext, ToolResult, ToolError
  │     ├── registry.py                   AgentToolRegistry (register/get/compose/execute + middleware chain)
  │     ├── mount.py                      ToolMountFlags + compose_enabled_tools (hàm thuần)
  │     ├── policies.py                   Tiền kiểm scope/budget, hậu spill, cắt token budget
  │     └── catalog/
  │           ├── retrieval.py            retrieval.query, retrieval.fanout
  │           ├── document.py             document.outline, document.summaries
  │           ├── facets.py               facets.check
  │           ├── memory.py               memory.recall_context
  │           ├── plan.py                 facet.plan (LLM phân rã khía cạnh, structured output)
  │           ├── spill.py                spill.read
  │           ├── compose.py              answer.compose_facet (LLM soạn theo khía cạnh)
  │           ├── verify.py               citation.verify_facet (xác định + LLM verifier thu hẹp)
  │           └── sandbox.py              sandbox.exec (bọc SandboxExecutor hiện có)
  ├── evidence_registry.py                [MỚI] Cấp số bằng chứng duy nhất trong run, dedupe theo (chunk_id, source_digest)
  ├── facet_tracker.py                    [MỚI] Trạng thái khía cạnh: danh sách facet, coverage, bản nháp+phán quyết theo facet
  ├── runtime/loop.py                     AgentLoopRunner: bước reasoner được thay bằng vòng hành động qua registry (xem §5)
  └── steps/ (planner/executor/finalizer…)  Bước chuyển thành adapter mỏng gọi tool, giữ nguyên cho rollback
```

### 3.1. Hợp đồng tool (học DeepTutor `tool_protocol.py`, điều chỉnh cho RAGFlash)

- `ToolDefinition`: `name`, `description`, `args_model` (Pydantic), `timeout_s` khai báo, `mode` (PIPELINE | MODEL_CALLABLE), `read_only`, `budget_cost` (quy đổi token/chi phí ước tính cho ngân sách lượt).
- `ToolContext` (máy chủ, Tier 5): `user_id`, `project_id`, `run_id`, `task_id`, `state_dir`, `evidence_dir`, `prepared_call` của LLMGateway theo caller, `cancellation` (token hợp nhất của CancellationController). Mọi giá trị này đến từ `PreparedChatStream`, không bao giờ từ tham số model gửi.
- `ToolResult`: `content` (cho model), `sources` (danh sách bản ghi bằng chứng đã qua EvidenceRegistry — tương đương `ToolResult.sources` của DeepTutor), `metadata`, `success`; lỗi nghiệp vụ trả `success=False` kèm thông điệp để model/loop tự sửa; lỗi hạ tầng LLM ném `LLMError` để loop map sang recoverable/terminal như hiện tại.
- Kiểm chứng biên: args vào `args_model` (kiểu, bắt buộc, min/max, enum) trước khi thực thi — sai tham số là lỗi của riêng lần gọi đó (kèm thông điệp sửa), không chết cả lượt. Khóa bắt đầu bằng `_` trong args do model gửi bị tước bỏ (DeepTutor).

### 3.2. Registry và thực thi (học harness pipeline, rút gọn cho Python)

`AgentToolRegistry.execute(name, ctx, args_model_instance) -> ToolResult` chạy chuỗi:

1. **Tiền kiểm**: tool có trong danh sách gắn của lượt không (không → lỗi cho lần gọi đó); kiểm phạm vi project/user từ `ToolContext`; kiểm ngân sách lượt còn lại.
2. **Thực thi**: bọc timeout bằng `asyncio.wait_for` theo khai báo của tool (gọi song song qua `run_db_task`/`asyncio.to_thread` như Phase 0.5 khi chạm DB/Qdrant sync); tín hiệu huỷ của lượt truyền xuống (đặc biệt `sandbox.exec` giữ cơ chế kill phía runner hiện có).
3. **Hậu xử lý** (danh sách policy đăng ký được): spill output lớn qua `SpillStore` sẵn có (đúng vai trò spill-policy của harness, nằm ở post-execute thay vì trong tool); cắt theo ngân sách token của tool; đăng ký bằng chứng vào `EvidenceRegistry` và gắn số thứ tự chuẩn trước khi trả cho model.

Mỗi lần gọi ghi một Span (tên `tool:<name>`) + metric theo tool (số lượt, lỗi, thời lượng, dung lượng spill) — dùng hạ tầng trace/metrics hiện có.

### 3.3. Chính sách gắn tool theo lượt (học DeepTutor `tool_composition.py`)

Hàm thuần `compose_enabled_tools(flags) -> list[str]` với `ToolMountFlags` suy từ run đã chuẩn bị: `has_documents`, `memory_enabled`, `has_spill`, `exhaustive_intent`, `tool_calling_enabled` (flag), `sandbox_enabled`. Phân loại tool thành ba nhóm như DeepTutor:

- **Luôn gắn khi đủ điều kiện** (auto-mounted, không cho người dùng tắt từng cái ở đợt đầu): `retrieval.*`, `document.outline`, `facets.check`, `memory.recall_context`, `spill.read` (khi đã có spill).
- **Pipeline-only** (loop gọi, model không thấy schema): `facet.plan`, `answer.compose_facet`, `citation.verify_facet`.
- **Model-callable khi bật tool-calling**: `retrieval.*`, `document.*`, `facets.check`, `spill.read`, `sandbox.exec`.

### 3.4. Evidence Registry và Facet Tracker (thiếu trong cả hai mẫu, RAGFlash phải tự làm)

Đây là hai thành phần quyết định việc sửa dứt điểm các lỗi Câu 2/3/5:

- **EvidenceRegistry**: mọi bằng chứng từ mọi lượt truy xuất (kể cả sandbox) đi qua một điểm đăng ký duy nhất trong run: cấp số thứ tự tăng dần không bao giờ dùng lại, dedupe theo `(chunk_id, source_digest)`, gắn nhãn tài liệu/trang. Chấm dứt tình trạng marker `[7]`/`[8]` bị loại oan và index trùng qua các lượt. Bản ghi bằng chứng vẫn dùng artifact hiện có trên đĩa làm nguồn bền.
- **FacetTracker**: `facet.plan` (một lần gọi LLM có cấu trúc ở planner: directive → danh sách facet nguyên tử kèm nhãn) tạo danh sách khía cạnh; mỗi lần truy xuất/chấm điểm cập nhật coverage theo facet; vòng soạn/chấm ở finalizer làm **theo từng facet** (`answer.compose_facet` với tập bằng chứng đã lọc theo facet → `citation.verify_facet` thu hẹp). Facet nào thiếu bằng chứng thì đánh dấu riêng facet đó và cho phép truy xuất bổ sung đúng facet đó — thay cho cơ chế "loại câu nào xấu thì mất câu đó" hiện tại. Kết quả cuối lắp ráp từ các facet đã đạt; best-draft retention (đã có) tiếp tục giữ bản lắp ráp tốt nhất.

### 3.5. Chạy song song các tool (đối chiếu hai mẫu, áp dụng cho RAGFlash)

Cả hai mẫu đều chạy song song có kiểm soát, nhưng khác triết lý an toàn:

- **DeepTutor** (`runtime/agentic/tool_dispatch.py`): một đợt model phát nhiều tool-call được thực thi **song song toàn bộ bằng `asyncio.gather`**, có trần cứng 15 call/đợt (`MAX_PARALLEL_TOOL_CALLS`, phần vượt bị bỏ qua kèm stub result để giữ cặp call/result cho lượt gọi API kế). Ba giai đoạn có thứ tự quanh phần song song: tool "rebinding" (đổi ngữ cảnh cho cả đợt) chạy tuần tự trước và các tool còn lại được bind lại ngữ cảnh mới; tool tạm dừng chờ người dùng chạy sau cùng. Các call trùng hệt nhau trong đợt (cùng tên + cùng tham số đã chuẩn hoá) bị collapse: lần đầu chạy thật, các bản sao nhận stub. Mỗi call vẫn có timeout/retry riêng theo chính sách của dispatcher.
- **deepseek-harness** (`core/tools/src/batch.ts` + `pipeline.ts`): an toàn mặc định **fail-closed** — chỉ khi định nghĩa tool khai báo `isConcurrencySafe(args)` trả đúng `true` thì call mới được xếp song song, còn lại là **độc quyền (barrier)**: nhóm song song chạy bằng bounded rolling pool (mặc định tối đa 10 call in-flight, cấu hình được theo batch), call độc quyền là rào chắn phải chờ nhóm trước xả hết. Phân loại được làm lại ngay trước khi bắt đầu từng call (đăng ký tool thay đổi giữa chừng vẫn áp dụng cho call chưa chạy). Kết quả và ngữ cảnh được **commit theo đúng thứ tự model gọi** bất kể hoàn thành trước sau; abort thì dừng nạp call mới, xả các call đã chạy, và tổng hợp kết quả lỗi giả cho các call bị bỏ qua để nhật ký vẫn hợp lệ.

**Áp dụng cho RAGFlash (hybrid lấy fail-closed của harness + dedupe/trần của DeepTutor):**

1. `ToolDefinition.concurrency_safe`: `bool` hoặc hàm `(args) -> bool`, mặc định `False` (fail-closed). Khai báo đợt đầu: `retrieval.*`, `document.outline`, `document.summaries`, `facets.check`, `memory.recall_context`, `spill.read`, `answer.compose_facet` (theo từng facet độc lập), `citation.verify_facet` (theo từng facet) là song song-được; `sandbox.exec` **không bao giờ** song song (dùng chung slot limiter + thư mục trạng thái của run); `facet.plan` đứng một mình ở planner.
2. **Bộ lập lịch đợt (batch scheduler) trong registry**: gom các call liên tiếp song song-được thành một pool có trần in-flight (`TOOL_MAX_PARALLEL_CALLS`, mặc định đề xuất 8 — dưới trần 10 của harness và 15 của DeepTutor vì RAGFlash đã có fanout nội bộ song song ở lớp dưới); call độc quyền là rào chắn xả pool trước/sau. Kết quả commit theo thứ tự gọi; EvidenceRegistry cấp số thứ tự bằng chứng **theo thứ tự commit** dưới một khóa tuần tự để số trích dẫn xác định, không phụ thuộc tốc độ hoàn thành.
3. **Chống bùng nổ song song lồng nhau**: `retrieval.fanout` đã song song theo biến thể ở lớp dưới, và soạn theo facet cũng song song — cả hai chia sẻ một ngân sách song song chung của lượt (semaphore cấp run) để tổng tải lên Qdrant/LLM gateway không nhân lên ngoài kiểm soát.
4. **Dedupe trong đợt** (DeepTutor): các call cùng tên + cùng tham số chuẩn hoá trong một đợt chỉ chạy một lần, bản sao nhận stub result; ghi audit `status=skipped` kèm lý do trùng.
5. **Trần đợt**: `TOOL_CALLS_PER_STEP_MAX` (đề xuất 12) — phần vượt không chạy, trả stub "hãy gọi lại ở lượt sau" và ghi audit `skipped` (giữ nguyên vẹn cặp call/result cho các provider đòi hỏi điều này khi chuyển sang tool-calling ở T2).
6. **Huỷ theo đợt**: tín hiệu huỷ của lượt truyền xuống mọi call đang chạy (`sandbox.exec` nhận huỷ qua cơ chế kill phía runner hiện có); call chưa chạy bị bỏ qua kèm stub + audit `skipped`, call đã chạy được xả tới cùng rồi mới settle (đúng semantics drain của harness).
7. **Ghi vết**: mỗi call trong đợt ghi một dòng `agent_tool_calls` với chung `batch_id` + `call_index` (cột đã có sẵn từ đợt làm bảng) kể cả khi bị bỏ qua/trùng, để truy vết song song tra cứu được sau này.

### 3.6. Khung mở rộng đa-mode: một hạ tầng tool, nhiều trình tự điều phối

Loop trong các mục trên là loop của **Normal mode** — mode mặc định duy nhất backend hiện có. Ba trục khái niệm hay bị trộn phải tách bạch ngay từ đầu (đây là chỗ hai dự án mẫu làm tốt và RAGFlash hiện chưa có):

| Trục | Ý nghĩa | Hiện trạng RAGFlash | Nguồn mẫu |
|---|---|---|---|
| **User mode** | Người dùng chọn (Normal, Plan, sau này Research…) — quyết định trình tự điều phối cả lượt | UI đã có nút Plan mode nhưng mới là trạng thái client (`useChatStore.isPlanMode`, đổi placeholder); **backend không nhận diện** (không có `plan_mode` nào trong `app/`) | DeepTutor capability; harness agent preset + plan-mode |
| **Execution route** | Hệ thống tự chọn trong một lượt Normal: `simple_rag` / SaC agent loop / `direct_rag_fallback` | Đã có ở intent_route (`should_use_simple_rag` + fallback khi lỗi recoverable) | DeepTutor: capability sở hữu lượt, route/tool surface suy từ ngữ cảnh |
| **Tool-calling mode** | Cách tool được gọi: `PIPELINE` / `MODEL_CALLABLE` (§2) | Chưa có (model viết code sandbox) | Cả hai mẫu |

**Bài học từ DeepTutor (đọc từ code):**

- Mỗi mode là một `TurnCapability` với `CapabilityManifest` tĩnh: tên, mô tả, danh sách stage, danh sách tool sử dụng, bí danh CLI, schema cấu hình yêu cầu. Đăng ký qua catalog nạp lười theo class-path; plugin ngoài đăng ký qua entry-point và không được ghi đè builtin.
- Orchestrator chuẩn hoá mọi đầu vào thành một ngữ cảnh lượt thống nhất rồi mới định tuyến tới capability; capability tự sở hữu trình tự nhiều bước và phát sự kiện theo stage của mình, nhưng kết quả cuối luôn qua cùng một phong bì (giá thành sử dụng, trạng thái hoàn tất).
- Gắn tool có hai kiểu rõ ràng trong `compose_enabled_tools`: **additive** (mode mặc định dùng chung bề mặt chat của người dùng rồi cộng thêm tool riêng) và **exclusive** (mode chuyên biệt độc quyền bề mặt: chỉ tool của nó + baseline tối thiểu + công cụ hỏi người dùng; ngoại lệ duy nhất là tool tri thức dùng chung khi có kho được chọn kèm). Tool thuộc capability bị loại khỏi bề mặt khi điều kiện gắn của nó không thỏa (ví dụ rag không có kho tri thức).
- Điều kiện tiên quyết của capability thất bại thì báo lỗi chuyên biệt, không bao giờ lách qua bằng cách ép kết thúc.

**Bài học từ deepseek-harness (đọc từ code):**

- Mode của agent là **preset dạng khai báo** trong bundle patch: mỗi preset chỉ là một bản ghi gồm id, tên, mô tả, thứ tự hiển thị và danh sách plugin kèm cấu hình từng plugin (kể cả tắt theo biểu thức điều kiện). Profile xếp nhiều lớp patch theo thứ tự ưu tiên; không sửa khai báo tại chỗ. Thêm một mode mới = thêm một khai báo, không sửa loop.
- Phiên giữ nguyên bản thiết lập lúc khởi tạo; thay đổi cấu hình/preset chỉ áp dụng cho phiên mới.
- Thay đổi ngữ cảnh chạy giữa phiên là **snapshot thay thế tường minh** được ghi nhật ký và chiếu lại khi khôi phục/rẽ nhánh — không âm thầm mutate trạng thái cũ.
- Plan mode không phải một vòng lặp riêng: nó là trạng thái ghi nhật ký của phiên (sự kiện thay toàn bộ giá trị, cái sau thắng); khi bật, một đoạn hướng dẫn được đưa vào mỗi yêu cầu model và tool `exit_plan_mode` mới được mở cho agent; lựa chọn của người dùng ở lại dạng pending tới bước chấp nhận kế tiếp; bộ máy phê duyệt/từ chối nằm ở tầng chính sách thực thi độc lập, không đọc/ghi trạng thái plan.

**Thiết kế cho RAGFlash:**

1. **`ModeDefinition`** (dataclass đóng băng, Tier 5 `app/services/agent/modes/`): `id` (enum `AgentMode`: `NORMAL` trước mắt; `PLAN`, `DEEP_RESEARCH` khai báo khi làm), `manifest` theo khuôn DeepTutor rút gọn (tên, mô tả, stages, tools_used, config mặc định), `loop_strategy` (`AGENT_LOOP` | `SIMPLE_PIPELINE` | `PLAN_GATED_LOOP` | sau này mở rộng), `mount_policy` (tham chiếu sang `compose_enabled_tools` với cờ riêng của mode), `budget_profile` (số lượt, số tool call, tổng thời gian), `approval_gates` (ví dụ `plan_review` — chặn nhóm tool ghi/thực thi cho tới khi được duyệt), `memory_profile` (recall tầng nào, trích xuất sau lượt có chạy không), `fallback_route`.
2. **`ModeRegistry`** (Tier 5): đăng ký các mode tích hợp sẵn lúc khởi tạo host theo dạng spec nạp-lười như DeepTutor (định danh + factory), chỉ bật các mode nằm trong settings `AGENT_MODES_ENABLED`; tra cứu mode lạ **fail-closed về NORMAL** kèm log cảnh báo.
3. **`ModeRouter`** (Tier 5, logic thuần là chủ yếu): nhận (lựa chọn của người dùng trong lượt hiện tại → mặc định của phiên → settings `AGENT_DEFAULT_MODE`), cộng tín hiệu ngữ cảnh (có tài liệu, exhaustive intent… chỉ ảnh hưởng *route trong mode*, không tự ý đổi mode của người dùng), và **đóng băng thành `ModeSnapshot`** gắn vào `AgentRunState` của lượt. Đổi mode giữa các lượt chỉ áp dụng từ lượt kế tiếp; snapshot của lượt đang chạy không bao giờ bị mutate (bài học revision-của-phiên và snapshot-thay-thế của harness). Việc chọn mode được ghi vết: trường mode trong metadata của run + dòng audit khi lượt bắt đầu (dùng lại bảng `agent_tool_calls` chỉ cho các call; mode snapshot lưu trong run state/metadata sẵn có).
4. **Quan hệ với execution route hiện tại**: route `simple_rag`/`sac`/`direct_rag_fallback` không phải user mode mà là *chiến lược nội bộ của NORMAL* (và sau này của các mode khác khi cần làm rõ nhanh). Khi làm `SIMPLE_PIPELINE` như một strategy của NORMAL thì nó dùng cùng tool qua registry (truy xuất + memory recall) thay vì đường riêng như hiện nay — điểm hợp nhất quan trọng để mọi mode chia sẻ một nguồn sự thật truy xuất.
5. **Plan mode (khi triển khai)**: không viết loop mới. `PLAN` dùng cùng `AGENT_LOOP` cộng hai thứ: (a) đoạn hướng dẫn plan trong prompt của planner/reasoner — học harness, trạng thái plan là dữ liệu ghi vết (trạng thái trong run state + metadata phiên), khôi phục được khi nối lại phiên; (b) cổng duyệt dạng **chính sách tiền-thực-thi** trong registry: `sandbox.exec` và các tool ghi bị chặn kèm phản hồi cho model cho tới khi người dùng duyệt qua luồng hỏi-đáp sẵn có (`ask_user` phía frontend đã có khung takeover); tool `plan.exit` (model-callable, chỉ disclose khi mode snapshot là PLAN) trình bày kế hoạch để duyệt. Frontend giữ nguyên trạng thái UI hiện tại, chỉ bổ sung gửi trường mode trong lượt gửi tin nhắn khi T-plan triển khai.
6. **Mode sâu tương lai (RESEARCH/BACKGROUND)**: exclusive composition kiểu DeepTutor (chỉ tool của mode + baseline tối thiểu) + chạy nền qua Celery khi lượt dài — cả hai đều là cấu hình của mode mới, không sửa registry/loop core.

**Checklist thêm một mode mới (không sửa loop core):** (1) khai báo `ModeDefinition` + manifest; (2) khai báo cờ gắn tool và tái dùng tool có sẵn (tool mới đi qua catalog §4 và hợp đồng §3.1); (3) chọn `loop_strategy` có sẵn — chỉ khi chiến lược chưa tồn tại mới thêm điểm mở rộng mới trong router; (4) cấu hình ngân sách/cổng duyệt bằng settings; (5) test conformance: danh sách tool được gắn đúng, tool ngoài danh sách bị chặn, golden SSE riêng của mode (nếu mode phát event công khai khác), và test snapshot (đổi mode không rò sang lượt đang chạy).

## 4. Catalog tool đợt đầu (chỉ tool có chủ sở hữu là code sẵn có)

| Tool | Chế độ | Bọc hàm hiện có | Timeout mặc định | Ghi chú |
|---|---|---|---|---|
| `memory.recall_context` | PIPELINE | `MemoryService.recall_context` + explicit prefs | 5s | Thay phần recall inline trong planner |
| `facet.plan` | PIPELINE (LLM) | Mới: structured output qua LLMGateway | 20s | Đầu ra: danh sách facet nguyên tử; fallback [] = một facet toàn câu hỏi |
| `retrieval.query` | PIPELINE + MODEL | `sdk.low_level.retrieval.retrieve` | 30s | Qua registry: scope project từ context |
| `retrieval.fanout` | PIPELINE + MODEL | `fanout_detailed` (giữ semantics partial/degraded) | 45s | Kết quả vào EvidenceRegistry |
| `document.outline` | PIPELINE + MODEL | `document_outline` | 20s | Shape đã được nêu đúng trong prompt; nay typed |
| `document.summaries` | PIPELINE | `list_document_summaries` | 10s | |
| `facets.check` | PIPELINE (+MODEL) | `sdk.utils.check_facets` | 5s | Trả `coverage` theo facet cho FacetTracker |
| `spill.read` | PIPELINE + MODEL | `SpillStore`/`read_spill_slice` | 5s | Đã scope theo run |
| `answer.compose_facet` | PIPELINE (LLM) | Tách từ finalizer_node hiện tại | 30s | Soạn đúng một facet, trích dẫn bắt buộc |
| `citation.verify_facet` | PIPELINE | Tách từ citation_validator + verifier thu hẹp | 20s | Chấm một facet; lỗi hạ tầng verifier = fail-open có log như hiện tại |
| `sandbox.exec` | MODEL_CALLABLE | `SandboxExecutor.execute` (AST validate + runner hiện có) | 120s (như hiện tại) | Lối thoát linh hoạt; AST/kill/slot limiter giữ nguyên |
| `llm.query`, `llm.extract_many` | MODEL_CALLABLE (sau) | `app/sdk/high_level/llm.py` (đã qua gateway) | 60s | Đợt sau nếu tool-calling ổn định |

Các hàm xử lý thuần (`rank`, `dedupe`, `chunk`, `cluster`, `parse_field`, `summarize`…) **không** thành tool: chúng là bước nội bộ của retrieval tool (bài học phân loại của DeepTutor: không phải thứ gì cũng phơi ra model).

## 5. Gắn vào loop: trình tự một lượt sau tái cấu trúc

```
planner:  memory.recall_context ─┐
          facet.plan ────────────┴→ FacetTracker khởi tạo (cùng fallback 1 facet)
search loop (tối đa max_turns):
  reasoner quyết định hành động tiếp theo:
    - PIPELINE mode (mặc định đợt đầu): hệ thống tự gọi retrieval theo facet chưa phủ
      (outline trước nếu exhaustive, còn lại fanout theo facet) — không qua model tự do
    - TOOL_CALLING mode (cờ bật): model phát tool-call theo schema đã gắn của lượt;
      sandbox.exec vẫn là một lựa chọn như tool khác
  registry.execute: tiền kiểm → chạy (timeout + huỷ) → hậu xử lý (spill, EvidenceRegistry)
  facets.check cập nhật coverage → observer quyết: facet nào còn thiếu bằng chứng thì
    truy xuất bổ sung đúng facet đó; đủ hết hoặc chạm trần lượt thì sang tổng hợp
synthesis:
  với mỗi facet: answer.compose_facet → citation.verify_facet
  facet đạt: giữ đoạn văn + trích dẫn; facet thiếu: gọi lại truy xuất 1 lần trong ngân sách,
    vẫn thiếu thì đoạn "chưa nêu trong đoạn trích đã truy xuất" riêng cho facet đó
  lắp ráp toàn văn theo thứ tự facet; best-draft retention chọn bản lắp ráp tốt nhất
memory_extractor: giữ nguyên (đã gắn cả đường simple_rag)
```

Hợp đồng SSE công khai không đổi ở các đợt đầu: kết quả tool được ánh xạ sang các event hiện có (`agent.code`→hành động của lượt, `agent.retrieval` cho bằng chứng mới, `agent.debugging` khi tool lỗi cần…), frontend không phải sửa cho tới khi muốn hiển thị chi tiết tool.

## 6. Tác động lên kiến trúc 6 tầng

1. **Tier 1**: bảng `agent_tool_calls` đã làm luôn (migration `b3c4d5e6f7a8`, model/DTO/repository/UnitOfWork/writer fail-safe `ToolCallAuditService` — xem ghi chú trạng thái đầu tài liệu); các đợt sau không đổi schema nữa trừ khi cần thêm cột cho T2/T3 (kèm migration riêng).
2. **Tier 2**: args models của tool nằm trong Tier 5 (nội bộ agent, không phải DTO API) — ghi rõ ngoại lệ này trong plan để khỏi lẫn với DTO HTTP. Event nội bộ mới nếu cần thêm vào `app/schemas/dto/` theo quy tắc sẵn có.
3. **Tier 3**: không đổi repository; các tool dùng repository/UoW hiện có qua service sẵn có.
4. **Tier 4**: `UnitOfWork` giữ nguyên; tool ghi bằng chứng/artifact dùng session riêng qua `run_db_task` như hiện tại.
5. **Tier 5**: tâm điểm thay đổi — thư mục `app/services/agent/tools/` mới, `evidence_registry.py`, `facet_tracker.py`, và `app/services/agent/modes/` (định nghĩa mode + registry + router theo §3.6); `runtime/loop.py` gọi qua registry theo snapshot mode của lượt; các step cũ thành adapter mỏng (rollback = tắt cờ chuyển host về `NodeHost` cũ). Mọi phương thức công khai gắn `@service_boundary`, logger module, không sync-blocking event loop.
6. **Tier 6**: không đổi endpoint công khai; `internal_sdk.py` giữ bridge cho sandbox runner (nơi code tự do vẫn gọi SDK qua HTTP tới cùng các hàm nền mà tool pipeline dùng — một nguồn sự thật cho logic truy xuất).

Thứ tự triển khai bottom-up: hợp đồng/registry (thuần, không I/O) → từng tool bọc hàm nền → gắn vào host/loop sau cờ → SDK adapter trong sandbox trỏ xuống cùng hàm nền (giai đoạn sau).

## 7. Cờ tính năng và ngân sách

| Settings mới | Mặc định | Ý nghĩa |
|---|---|---|
| `AGENT_TOOLS_ENABLED` | `True` (sau T1) | Tắt = quay về NodeHost cũ ngay, không deploy lại |
| `AGENT_TOOL_CALLING_ENABLED` | `False` | Bật reasoner phát tool-call thay vì viết code sandbox (T2) |
| `AGENT_FACET_PIPELINE_ENABLED` | `False` | Bật soạn/chấm theo facet ở finalizer (T3) |
| `TOOL_TIMEOUT_*` theo nhóm retrieval/outline/compose/verify | theo bảng §4 | Áp qua `asyncio.wait_for` trong registry |
| `TOOL_CALL_BUDGET_PER_RUN` | ví dụ 12 lần gọi | Chặn vòng lặp vô hạn; chạm trần → observer dừng và tổng hợp những gì có |
| `TOOL_MAX_PARALLEL_CALLS` | 8 | Trần call in-flight trong một đợt song song (§3.5); call độc quyền luôn là rào chắn |
| `TOOL_CALLS_PER_STEP_MAX` | 12 | Trần số call một bước model được phát; phần vượt bị bỏ qua kèm stub + audit `skipped` |
| `AGENT_MODES_ENABLED` | `normal` | Danh sách mode được phép đăng ký (mode lạ bị loại ở registry); thêm mode mới = thêm định danh tại đây + khai báo |
| `AGENT_DEFAULT_MODE` | `normal` | Mode mặc định khi lượt không mang lựa chọn của người dùng |

## 8. Lộ trình theo phase

| Phase | Nội dung | Độ lớn | Điều kiện tiên quyết |
|---|---|---|---|
| **T0** | Hợp đồng + registry + mount policy + middleware (tiền kiểm, timeout, spill hậu xử lý, bộ lập lịch song song §3.5) + cờ + khung mode (`ModeDefinition`/`ModeRegistry`/`ModeRouter` với duy nhất NORMAL, snapshot đóng băng theo lượt); chưa đổi hành vi. Bảng `agent_tool_calls` đã làm xong trước phase này (migration `b3c4d5e6f7a8`) | 2–3 ngày | Không |
| **T1** | Các tool truy xuất xác định (`retrieval.*`, `document.*`, `facets.check`, `memory.recall_context`, `spill.read`) chạy qua registry từ host pipeline; SDK trong sandbox chuyển xuống cùng hàm nền (adapter mỏng), giữ nguyên hành vi ngoài | 3–4 ngày | T0 |
| **T2** | Reasoner qua function-calling: schema tool theo mount policy gửi cho model, adapter đổi tool-call thành lần gọi registry, `sandbox.exec` là một tool trong danh sách; cờ riêng, canary theo người dùng nội bộ | 4–5 ngày | T1 + gateway tool-calls đã chuẩn hoá ở mọi adapter đang dùng (kiểm chứng trước khi bắt đầu; provider thiếu thì giữ sandbox cho provider đó) |
| **T3** | Facet pipeline: `facet.plan` + FacetTracker + `answer.compose_facet`/`citation.verify_facet` theo facet + EvidenceRegistry thống nhất số thứ tự; best-draft áp trên bản lắp ráp | 4–6 ngày | T1 (độc lập T2 — làm song song được) |
| **T4** | Ổn định: golden SSE parity, chạy lại bộ 5 câu browser làm nghiệm thu, test conformance khung mode (đăng ký một mode giả trong test chạy trọn vòng đời mà không sửa loop core), dọn các vá tạm (strip-await chỉ còn cần cho sandbox mode; prompt shape dài có thể rút), tài liệu vận hành | 3–5 ngày + 1 tuần canary | T2/T3 |

## 9. Tiêu chí nghiệm thu (đo bằng bộ test hôm 2026-12-15)

- [ ] **Tuân thủ 6 tầng + không phá hợp đồng SSE**: golden test `test_sse_contract_golden.py` pass không sửa kỳ vọng; tắt `AGENT_TOOLS_ENABLED` quay về luồng cũ trong một lần khởi động lại.
- [ ] **Hết lớp lỗi đoán hình dạng dữ liệu**: các tool truy xuất không còn phụ thuộc model nhớ khóa trả về (kiểm chứng: tắt các đoạn prompt ghi shape dài vẫn chạy đúng nhờ typed args/results).
- [ ] **Không mất facet**: bộ 5 câu browser — Câu 2 đủ 3 ý với số ngày đúng nhãn (7 nguyên lương, 2 hưởng 70%, 0 không lương), Câu 3 đủ cả ý phân xử và đúng thứ trong tuần, Câu 5 đủ 3 ý; Câu 1, 4 và câu đếm điều giữ nguyên đạt.
- [ ] **Quan sát được**: mỗi lần gọi tool có span + metric (số lượt, lỗi, thời lượng, spill) và vết trong run state; lỗi một tool chỉ làm hỏng lần gọi đó (trừ lỗi hạ tầng LLM đã có map recoverable/terminal).
- [ ] **An toàn phạm vi**: model không tự khai được user/project/thư mục; tool nào cũng chỉ thấy dữ liệu của project trong ngữ cảnh lượt (test xuyên project như các test memory hiện có).
- [ ] **Ngân sách**: lượt chạm trần số lần gọi/thời gian thì tổng hợp phần đã có thay vì treo; timeout từng tool độc lập với tổng thời gian stream.
- [ ] **Song song có kiểm soát** (§3.5): call độc quyền là rào chắn, call song song-được chạy trong pool có trần; kết quả commit đúng thứ tự gọi và số trích dẫn xác định; call trùng/vượt trần bị bỏ qua kèm stub + dòng audit `skipped` cùng `batch_id`; huỷ giữa đợt xả các call đã chạy và không làm mất cặp call/result.
- [ ] **Mở rộng mode không sửa loop core** (§3.6): thêm một mode mới chỉ bằng khai báo + cấu hình (kiểm chứng bằng mode giả trong test chạy trọn lượt); đổi mode giữa các lượt không rò danh sách tool của mode cũ sang lượt đang chạy (snapshot đóng băng); mode lạ bị loại fail-closed về NORMAL.

## 10. Rủi ro và phương án lui

- **Provider khác nhau hỗ trợ tool-calling khác nhau** (đặc biệt BYOK): T2 chỉ bật cho route đã kiểm chứng; các route còn lại giữ sandbox mode. Không ép "một cỡ cho mọi model".
- **Chi phí/trễ**: facet pipeline nhân số lần gọi LLM ở khâu cuối; có trần ngân sách lượt và tắt được bằng cờ, đồng thời chỉ bật khi câu hỏi đa khía cạnh (đơn khía cạnh đi đường cũ).
- **Độ phức tạp của EvidenceRegistry**: đây là thay đổi đụng invariant trích dẫn sẵn có ("không bao giờ đánh số lại"); làm ở T3, sau khi T1 ổn định, kèm chạy toàn bộ test citation.
- **Lui toàn cục**: mọi phase nằm sau cờ; `NodeHost` cũ giữ nguyên tới hết T4, chỉ gỡ khi canary đạt tiêu chí §9.

## 11. Các quyết định đã chốt (khuyến nghị có lý do, áp dụng từ T0/T2)

1. **Model cho các cuộc gọi cấu trúc (`facet.plan`, tool-calling) bám theo route người dùng đang chọn (BYOK hoặc platform theo lựa chọn của phiên)** — khuyến nghị:

   - Tôn trọng lựa chọn và chi phí của người dùng (đặc biệt BYOK): nhất quán với mọi bước hiện tại vốn đều đi qua `prepare_gateway_call`; không tự ý đổi sang key platform trả phí.
   - Chỉ **lùi về cấu trúc tối thiểu** khi provider không hỗ trợ năng lực cần thiết (structured output/function-calling): `facet.plan` rơi về fallback một facet; tool-calling rơi về sandbox mode cho route đó. Phân biệt rõ "không hỗ trợ tính năng" với "hết quota (429)": trường hợp sau **không** tự chuyển sang platform key — lỗi hiển thị đúng như lỗi quota (đã sửa ở reasoner đợt trước), tránh âm thầm phát sinh chi phí.
   - Đổi model giữa chừng trong phiên vẫn đi qua cơ chế capability projection hiện có của gateway; mọi lần gọi cấu trúc đều ghi vào `agent_tool_calls` kèm route/model đã dùng (khi có) để truy vết.

2. **Facet được phân rã bằng một lần gọi LLM có cấu trúc ở planner, kèm fallback một facet khi lỗi** — chốt theo khuyến nghị: planner đã có sẵn directive + memory recall; chi phí một lần gọi đổi lấy khả năng truy vết/truy xuất bổ sung theo từng ý (đây là gốc của phần lớn lỗi mất facet). Lỗi phân rã (timeout/JSON hỏng) không bao giờ chặn câu trả lời: rơi về một facet ôm toàn câu hỏi và luồng cũ chạy tiếp.
3. **`sandbox.exec` giữ luôn là tool model-callable ở trạng thái cuối** — chốt theo khuyến nghị: đây là điểm khác biệt SaC so với DeepTutor thuần tool-calling và là lối thoát cho câu hỏi tính toán tự do mà pipeline cứng không chứa được. Tool này mặc định xếp loại độc quyền (barrier) trong bộ lập lịch song song (§3.5) và giữ nguyên toàn bộ hàng rào hiện tại (AST validate, runner kill khi huỷ, slot limiter).

## 12. Backlog mở rộng: tool học từ hai dự án mẫu + cải tiến liên quan

Mục này là backlog sau các phase T0–T4, xếp theo giá trị cho RAGFlash (không phải độ "hoành tráng"). Mỗi mục ghi rõ nguồn mẫu để khi làm thì đối chiếu code thật, không làm theo trí nhớ.

### 12.1. Tool ứng viên

| Ưu tiên | Tool | Học từ | Giải quyết gì ở RAGFlash | Đã làm |
|---|---|---|---|---|
| P0 | `document.list` — kiểm kê tài liệu trong project (tên, trạng thái, số chunk/trang) | DeepTutor `kb_files` (tool liệt kê kho được gắn theo ngữ cảnh) | Câu hỏi bao quát/đa tài liệu ("những tài liệu nào nói về X", đếm tài liệu) hiện chỉ có summaries; inventory metadata rẻ và xác định, không qua vector search | ✅ |
| P0 | `document.read` — đọc trực tiếp theo tài liệu + trang/khoảng chunk (phân trang theo offset, kèm ảnh cho chunk hình) | DeepTutor `read_source` (đọc theo trang/vùng) + harness `read` của tool-fs (đánh số dòng, offset/limit có trần) và `read-image` | Cho phép đào sâu một điều khoản/trang cụ thể và kiểm chứng claim về biểu đồ/hình (chunk `diagram_image` hiện model không đọc được ảnh); giảm phụ thuộc top-k khi đã biết vị trí | ✅ |
| P1 | `skill.read` — nạp hướng dẫn chuyên môn theo tên từ thư viện skill của triển khai/project | DeepTutor `read_skill` (gắn theo cờ `has_skills`); harness skill-filesystem + preset skills | Nền cho các dự án chuyên môn (thuế/code/pháp lý): gói chuyên môn = skill + tool + prompt mẫu, nạp theo nhu cầu thay vì phình system prompt; khớp định hướng "base cho dự án chuyên môn" | ✅ (kèm `skill.list`) |
| P1 | `web.search` + `web.fetch` thật | DeepTutor `web_search`/`web_fetch`; harness `tool-web` (chỉ hiển thị khi provider sẵn sàng theo route, output bị spill-policy quản, hướng dẫn coi nội dung web là dữ liệu không tin cậy) | Hiện `sdk.search.web_many/deep_search` chỉ là fallback về tìm trong kho (MVP). Tool web thật mở rộng câu hỏi ngoài kho; bắt buộc kèm: cổng sẵn sàng, trần output qua spill, hướng dẫn chống tiêm chỉ thị trong nội dung web | ✅ (chờ khóa `TAVILY_API_KEY`/`BRAVE_API_KEY` để mở cổng) |
| P1 | `memory.remember` tường minh | DeepTutor `write_memory` (auto-mounted, tool ghi bộ nhớ do model chủ động gọi) | Bổ trợ trích xuất ngầm: người dùng nói "ghi nhớ điều này" thì loop ghi ngay thay vì chờ consolidator; vẫn qua cùng đường kiểm chứng nghiệp vụ của consolidator (dedup, guardrail bí mật) | ✅ |
| P1 | `todo.write` — danh sách việc hoàn chỉnh thay thế danh sách cũ, có trạng thái từng việc | Harness `tool-todo` (danh sách đầy đủ thay thế, trạng thái pending/in_progress/completed) | Hiển thị tiến độ cho mode sâu (Plan/Research): gắn với FacetTracker để người dùng thấy facet nào xong; chi phí triển khai thấp vì trạng thái đã có, chỉ thêm bề mặt tool + hiển thị | ✅ |
| P2 | `ask_user` — tạm dừng lượt chờ người dùng trả lời rồi chạy tiếp trong cùng lượt | DeepTutor `ask_user` (`pause_for_user` trong ToolResult, runtime giữ lượt và thay câu trả lời vào tin nhắn của tool); harness user-questions + PlanReviewPanel (frontend RAGFlash đã có khung takeover tương ứng) | Câu hỏi thiếu ngữ cảnh/mâu thuẫn biện pháp: thay vì đoán hoặc từ chối, hỏi làm rõ một lần trong lượt. Đòi hỏi trạng thái lượt treo bền (run đang chờ) — chỉ làm khi có nhu cầu sản phẩm rõ | ◐ (đã đánh giá: chưa có hạ tầng pause/resume, để phase riêng) |
| P2 | Tool hệ thống tệp cho workspace (`read`/`write`/`edit`/tìm kiếm) | Harness `tool-fs` + `tool-fs-search` (đường dẫn chuẩn hoá bởi backend filesystem, trần dòng/ký tự, chính sách quan sát) | Nền cho biến thể dự án code: thao tác tệp có kiểm chứng thay vì bắt model viết code sandbox cho việc đọc/ghi đơn giản; giảm lỗi sinh code cho thao tác tệp | ☐ |
| P2 | `subagent.spawn` — phái một nhánh con độc lập (một facet/một câu hỏi con) trả về bằng chứng + kết luận có trích dẫn | Harness `tool-subagent` (subagent trong cùng tiến trình, độ sâu ngữ cảnh bị chặn); DeepTutor `consult_subagent` | Mode nghiên cứu sâu: các nhánh facet chạy độc lập thật sự (ngân sách/độ sâu riêng) thay vì một loop ôm hết; chỉ đáng làm khi có mode Research | ☐ |
| P2 | Adapter MCP (tool ngoài qua giao thức MCP, schema gốc giữ nguyên) | DeepTutor adapter tools (`raw_parameters` giữ nguyên JSON Schema thượng nguồn) + deferred disclosure; harness `mcp-client`/`mcp-manager` | Đường tích hợp hệ thống ngoài cho bản chuyên môn (CSDL thuế, CRM…) mà không fork registry; cần rà soát bảo mật riêng (tool lạ = bề mặt tấn công) | ☐ |
| P3 | `session.search` — tìm và trích lại các lượt hội thoại cũ của chính người dùng | Harness `session-reference` (phần tham chiếu phiên được spill thành artifact đọc được); L1 stamps hiện tại chỉ là nhãn, không đọc lại nội dung | Trả lời kiểu "lần trước tôi hỏi gì/how we decided" sâu hơn stamp; cân nhắc riêng tư/phạm vi theo người dùng | ☐ |
| P3 | `jobs.*` — chạy nền dài có hủy được (nghiên cứu dài, kiểm kê lại toàn bộ) | Harness `jobs` + `schedule`; DeepTutor `cron` | Chỉ khi có mode chạy nền; hạ tầng hàng đợi Celery hiện tại là nền sẵn có | ☐ |

### 12.2. Cải tiến liên quan không phải tool

1. **Khai lộ dần tool (progressive disclosure)** — khi số tool model-callable vượt ~15 (sau khi có thêm tool ở §12.1 và domain pack), áp dụng kiểu DeepTutor: prompt ban đầu chỉ nêu một dòng cho các tool deferred, model gọi `load_tools` để nạp schema đầy đủ. Tránh phình ngữ cảnh và nhiễu lựa chọn.
2. **Thẻ trình bày từng lần gọi tool phía người dùng** — học harness `presentCall/presentResult` và metadata truy vết của DeepTutor (kể cả việc tước tham số nhạy cảm khỏi dữ liệu hiển thị): frontend hiện chỉ có "Quá trình xử lý (N bước)" gộp chung; hiển thị theo từng tool (tên thân thiện, trạng thái, thời lượng, số bằng chứng) giúp người dùng tin tưởng và debug.
3. **Chính sách phê duyệt tiền-thực-thi** — học approval của harness: các tool ghi/thực thi (sandbox, memory.remember, skill ghi) đi qua cổng phê duyệt theo mức rủi ro trong các mode nhạy cảm (Plan mode §3.6 là trường hợp đầu tiên), kèm lý do một câu cho người dùng như `sandbox_permissions + justification` của harness.
4. **Bộ kiểm thử hồi quy theo tool + bộ câu hỏi chuẩn** — học cơ chế snapshot của harness (chạy lại phiên đã ghi) và module đánh giá memory của DeepTutor: đóng gói bộ 5 câu browser + câu đếm điều làm bài kiểm thử sống chạy lại được sau mỗi đợt đổi model/prompt, chấm theo facet giữ được và số liệu đúng — thay vì phán đoán cảm tính sau mỗi sửa.
5. **Chiếu năng lực khi đổi model giữa phiên** — khi người dùng đổi BYOK/model trong cùng phiên, danh sách tool và chế độ gọi được suy lại theo snapshot của lượt (nền là cơ chế capability projection của gateway hiện có); tool không còn tương thích thì bị loại khỏi bề mặt lượt đó thay vì lỗi lúc gọi.
6. **Nén ngữ cảnh phiên dài** — nối tiếp M0 (§trụ cột A của MEMORY_UPGRADE_PLAN): chính sách tỉa kết quả tool cũ trong working memory khi phiên dài (học `compaction-tool-result-pruner` của harness: giữ đầu/đuôi, phần giữa thay bằng dấu cắt, ngưỡng cấu hình được). Ưu tiên dưới các mục tool ở trên vì M0 đã có ngân sách token + spill.
