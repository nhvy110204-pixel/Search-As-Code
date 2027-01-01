# 14 — Agent Tools, Facet Pipeline & Prompts

> Công cụ mà model được gọi trong agent: hợp đồng tool, registry + mount theo mode/capability, chạy tool có giới hạn ngân sách/audit/spill, facet pipeline (chia câu hỏi → truy xuất từng facet → soạn → kiểm chứng), web search/fetch, skills — và hệ thống prompt `.txt` nạp bằng template.
> ← INDEX: [README.md](README.md)

## 1. Việc của node này

- Node này **làm**: định nghĩa mọi tool model nhìn thấy được, kiểm soát tool nào được mount cho lượt chạy nào, thực thi tool (đồng bộ/parallel/native tool-calling của provider), đảm bảo output tool được kiểm chứng bằng chứng trước khi thành câu trả lời; quản lý toàn bộ prompt hệ thống dạng file.
- Node này **không làm**: vòng lặp điều phối steps (ở [13](13-agent-steps.md)/[10](10-agent-runtime.md)); sandbox engine (ở [17](17-guardrails-sandbox.md) — node này chỉ có tool bọc quanh); memory core (ở [15](15-memory.md) — tool `memory.recall_context` chỉ là vỏ gọi sang node 15).

## 2. File chính

**Hạ tầng tool**

| File | Vai trò | Entry quan trọng |
|---|---|---|
| `app/services/agent/tools/contract.py` | Hợp đồng: định nghĩa tool, ngữ cảnh gọi, kết quả/lỗi chuẩn | `ToolDefinition`, `ToolContext`, `ToolResult`, `ToolMode` |
| `app/services/agent/tools/registry.py` | Registry lượt chạy: lọc theo mount/capability, giới hạn calls/step + parallel, cắt output theo token, audit từng call | `AgentToolRegistry`, `ToolCallRequest` |
| `app/services/agent/tools/mount.py` | Quyết định tool nào được gắn cho mode/turn hiện tại (theo [11](11-agent-modes.md) + flag runtime) | `compose_enabled_tools`, `model_visible_tools`, `pipeline_tools`, `ToolMountFlags` |
| `app/services/agent/tools/host.py` | Cầu nối runtime↔tools: dựng registry mặc định, bơm steps ([13](13-agent-steps.md)) làm node host | `ToolHost` |
| `app/services/agent/tools/tool_calling.py` | Native tool-calling: phát hiện provider hỗ trợ, chuyển tool-call của model thành actions, parse action JSON dự phòng | `gateway_supports_native_tool_calling`, `parse_json_action` |
| `app/services/agent/tools/__init__.py` | Export contract/mount/registry | — |

**Facet pipeline (đường grounded chính)**

| File | Vai trò | Entry quan trọng |
|---|---|---|
| `app/services/agent/tools/facet_pipeline.py` | Điều phối facet: chạy từng facet (plan→retrieve→compose→verify), facet thiếu bằng chứng hoặc coverage yếu (overlap thuật ngữ tốt nhất < 0.5) được bổ sung đúng một lần `retrieval.fanout` với `variants=[facet]` (`base_query` là directive, SDK tự gắn vào từng variant), quản ngân sách tool của facet/run, kiểm numeric consistency | `FacetPipeline` |
| `app/services/agent/tools/facet_evidence.py` | Chọn/lọc hits làm bằng chứng của facet, đối chiếu evidence registry + citation evidence | `select_evidence_hits`, `resolve_evidence_registry` |
| `app/services/agent/tools/facet_split.py` | Tách câu hỏi dài thành các facet con (cắt theo câu/đoạn, gộp nhóm) | `split_facets`, `facet_groups_for_split` |
| `app/services/agent/tools/numeric_consistency.py` | Kiểm nhất quán số học của câu trả lời: tổng ngày, phân bổ, band, tiền | `extract_total_days`, `extract_bands`, `NumericViolation` |

**Catalog tool** (`app/services/agent/tools/catalog/`, đăng ký bởi `build_default_registry` trong `catalog/__init__.py`)

| File | Tool(s) | Ghi chú |
|---|---|---|
| `retrieval.py` | `retrieval.query`, `retrieval.fanout` | Qua SDK [16](16-sac-sdk-runner.md) → [07](07-retrieval-search-citations.md); có timeout riêng |
| `document.py` | `document.outline`, `document.summaries` | Chỉ khi tài liệu đang trong ngữ cảnh (`_in_context`) |
| `document_read.py` | `document.list`, `document.read` | Đọc chunk/ảnh trực tiếp từ DB, có preview URL |
| `compose.py` | `answer.compose_facet` | Soạn đoạn trả lời cho một facet bằng LLM (prompt `compose_*`) |
| `verify.py` | `citation.verify_facet` | Kiểm chứng đoạn soạn với bằng chứng (dùng [13](13-agent-steps.md) `citation_support`) |
| `plan.py` | `facet.plan` | Tách facet bằng LLM (prompt `facet_plan_system`) |
| `facets.py` | `facets.check` | Kiểm tiến độ các facet còn thiếu |
| `ask_user.py` | `ask_user` | Hỏi người dùng giữa lượt qua broker của [10](10-agent-runtime.md) |
| `skills_memory_todo.py` | `skill.list/read`, `memory.remember`, `todo.write` | Skills đọc từ `AGENT_SKILLS_DIR`; remember ghi qua [15](15-memory.md) |
| `memory.py` → thuộc [15](15-memory.md) | `memory.recall_context` | Xem node 15 |
| `sandbox.py` → thuộc [17](17-guardrails-sandbox.md) | `sandbox.exec` | Xem node 17 |
| `spill.py` | `spill.read` | Đọc output lớn đã spill theo lát ([16](16-sac-sdk-runner.md) spill store) |
| `web.py` | `web.search`, `web.fetch` | Provider cấu hình qua settings; validate URL/IP chống SSRF |
| `llm_helpers.py` | — (helper) | `resolve_gateway`, `complete_text`, `stream_text` dùng chung bởi catalog |
| `catalog/__init__.py` | `build_default_registry` | Nơi duy nhất đăng ký tool mặc định |

Skills của agent nằm ở thư mục cấu hình `AGENT_SKILLS_DIR` (mặc định `"skills"` — tức `backend/skills/`); skill mẫu trong repo: `backend/skills/leave-policy/SKILL.md` (kỹ năng trả lời chính sách nghỉ phép, được `skill.list`/`skill.read` đọc qua `skills_memory_todo.py`).

Bảng tra cứu sinh tự động toàn bộ tool (tên, mô tả, mode, handler, args model) và `tools_used` theo mode: [`reference-tools.md`](reference-tools.md).

Đường dẫn đầy đủ các file catalog ở bảng trên (thư mục `app/services/agent/tools/catalog/`): `app/services/agent/tools/catalog/ask_user.py`, `app/services/agent/tools/catalog/compose.py`, `app/services/agent/tools/catalog/document.py`, `app/services/agent/tools/catalog/document_read.py`, `app/services/agent/tools/catalog/facets.py`, `app/services/agent/tools/catalog/llm_helpers.py`, `app/services/agent/tools/catalog/plan.py`, `app/services/agent/tools/catalog/retrieval.py`, `app/services/agent/tools/catalog/skills_memory_todo.py`, `app/services/agent/tools/catalog/spill.py`, `app/services/agent/tools/catalog/verify.py`, `app/services/agent/tools/catalog/web.py` (cùng `app/services/agent/tools/catalog/memory.py` ở [15](15-memory.md) và `app/services/agent/tools/catalog/sandbox.py` ở [17](17-guardrails-sandbox.md)).

**Prompts**

| File | Vai trò |
|---|---|
| `app/services/agent/prompts/__init__.py` | Loader: `load_prompt(name)` đọc `.txt` nguyên văn; `render_prompt(name, vars)` thay `$token` (string.Template) |
| `app/services/agent/prompts/planner_system.txt` | Prompt lập kế hoạch (lớn nhất) |
| `app/services/agent/prompts/facet_plan_system.txt`, `compose_system.txt`, `compose_discipline.txt`, `verify_facet_system.txt` | Prompt cho facet tools |
| `app/services/agent/prompts/finalizer_system.txt`, `finalizer_discipline.txt`, `finalizer_repair_system.txt`, `finalizer_history.txt`, `finalizer_compute_system.txt`, `citation_verifier_system.txt` | Prompt tổng hợp/sửa/kiểm chứng của [13](13-agent-steps.md) |
| `app/services/agent/prompts/direct_rag_fallback_system.txt` | Prompt fallback của [09](09-chat-sessions-streaming.md) |
| `app/services/agent/prompts/history_compaction_system.txt`, `history_meta_system.txt`, `followup_classify_system.txt`, `scope_classify_system.txt` | Prompt của [09](09-chat-sessions-streaming.md) compaction/followup/scope |
| `app/services/agent/prompts/memory_consolidator_system.txt` | Prompt consolidator của [15](15-memory.md) |

## 3. Flow

```
Mode snapshot (11) + flags runtime → mount.compose_enabled_tools → tập tool của lượt
→ model (native tool-calling nếu provider hỗ trợ, không thì JSON action)
→ registry kiểm: tool có tồn tại? đúng mount? còn ngân sách (tool_call_budget_per_run)?
→ chạy tool (timeout riêng từng catalog, parallel có giới hạn) → audit (10)
→ output lớn → spill (10/16); output về facet → facet_evidence lọc bằng chứng
→ numeric_consistency + verify kiểm trước khi compose/finalize ([13])
```

## 4. Invariants / gotchas

- **Ngân sách tool là luật cứng**: `TOOL_CALL_BUDGET_PER_RUN` + budget theo mode ([11](11-agent-modes.md)); hết ngân sách thì tool bị từ chối có cấu trúc, không phải chạy lố im lặng.
- Muốn thêm tool: tạo catalog module có `register_*_tools(registry)`, đăng ký trong `catalog/__init__.py:build_default_registry`, thêm vào mount nếu chỉ một số mode được thấy, và thêm vào danh sách `tools_used` của mode nếu cần hiển thị. Đăng ký suông không mount = model không thấy.
- Prompt là file `.txt` — sửa hành vi ngôn ngữ của agent thường là sửa `.txt`, không sửa code. `render_prompt` dùng `$token`: tên biến trong template phải có trong dict truyền vào, thiếu là lỗi lúc chạy.
- `web.py` là bề mặt SSRF lớn nhất của hệ: mọi đường fetch đều qua `_validate_url`/chặn IP nội bộ — đừng bypass để "cho tiện".
- Tool output không mặc định đáng tin: facet pipeline bắt output trả qua `facet_evidence` + numeric check trước khi vào câu trả lời.

## 5. Liên kết graph

- **Upstream**: [13](13-agent-steps.md) executor/planner, [10](10-agent-runtime.md) free loop + host.
- **Downstream**: [16](16-sac-sdk-runner.md) retrieval/spill; [17](17-guardrails-sandbox.md) sandbox; [15](15-memory.md) recall/remember; [08](08-llm-provider-gateway.md) compose/plan/verify; [07](07-retrieval-search-citations.md) qua document tools.

## 6. Test liên quan

`tests/test_agent_tools_t0.py`, `tests/test_agent_tools_t1_t3_t2.py`, `tests/test_agent_tools_web.py`, `tests/test_agent_tools_document_read.py`, `tests/test_agent_tools_skills_memory_todo.py`, `tests/test_agent_prompts.py`, `tests/test_tool_capability_gate.py`, `tests/test_facet_grouping.py`, `tests/test_planner_parallel_seed.py`
