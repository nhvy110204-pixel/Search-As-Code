# 11 — Agent Modes (normal / chat / plan / sac)

> Mỗi mode là một "cách chạy agent" được khai báo thành dữ liệu: stages, tools được phép, loop-strategy, budget profile, cổng duyệt. Router chọn mode từ state → session → settings → mặc định, luôn fail-closed về `normal`.
> ← INDEX: [README.md](README.md)

## 1. Việc của node này

- Node này **làm**: định nghĩa hợp đồng mode (`ModeDefinition`/`ModeSnapshot`), registry các mode bật (`AGENT_MODES_ENABLED`), router phân giải và kiểm tra tính hợp lệ của mode do client gửi, dựng tài liệu kế hoạch để người duyệt (plan document).
- Node này **không làm**: thực thi mode (ở [10](10-agent-runtime.md) dispatch + [13](13-agent-steps.md) steps); slash command đổi mode (ở [12](12-agent-slash-commands.md) — command chỉ *đề xuất* mode, router ở đây mới *quyết định*).

## 2. File chính

| File | Vai trò | Entry quan trọng |
|---|---|---|
| `app/services/agent/modes/contract.py` | Hợp đồng: enum mode/strategy, `BudgetProfile`, định nghĩa tĩnh `ModeDefinition`, ảnh chụp lúc chạy `ModeSnapshot` | `AgentMode`, `LoopStrategy`, `ModeSnapshot.from_definition` |
| `app/services/agent/modes/registry.py` | Đăng ký 4 mode đang bật; mode lạ fail-closed về NORMAL | `build_default_mode_registry`, `ModeRegistry.get` |
| `app/services/agent/modes/router.py` | Phân giải ưu tiên state→session→settings→`AGENT_DEFAULT_MODE`; `resolve_requested` validate mode client gửi | `ModeRouter.resolve`, `resolve_requested`, `resolve_for_state` |
| `app/services/agent/modes/plan.py` | Dựng văn bản kế hoạch (mục tiêu + facets + bước chạy) để runtime trình bày và lưu xuống phiên | `build_plan_document` |
| `app/services/agent/modes/__init__.py` | Export contract/registry/router | — |

## 3. Bốn mode hiện hành (registry.py)

| Mode | Strategy | Stages tóm tắt | Đặc điểm |
|---|---|---|---|
| `normal` ("Tài liệu") | `SIMPLE_PIPELINE` | planner → finalizer → citation_validator → memory_extractor | Grounded QA trên tài liệu, **không chạy code**. Có facet-pipeline bên dưới ([14](14-agent-tools.md)) |
| `chat` ("Thường") | `FREE_LOOP` | model_loop | Model tự quyết gọi tool hay trả lời; cổng `ask_user`; budget 8 turns/10 tool calls |
| `plan` ("Plan") | `PLAN_GATED_LOOP` | planner → **present plan** → (lượt sau) duyệt → grounded execution | Plan là trạng thái bền theo phiên (metadata `plan`: active/doc/pending_execution): mỗi lượt chat khi plan đang draft là một góp ý sửa plan, lượt kết thúc bằng việc trình bày (không treo broker); `POST /chat-sessions/{id}/plan/approve` mới thực thi. Tắt plan bằng cách đổi mode của phiên (`plan_active`) |
| `sac` ("SaC") | `AGENT_LOOP` (kế thừa normal + sandbox) | như legacy normal + `sandbox.exec` | Reasoner viết code SDK chạy sandbox ([17](17-guardrails-sandbox.md)); cổng duyệt `sandbox_exec`; fallback `direct_rag_fallback` |

`deep_research` có trong enum `AgentMode` nhưng **chưa đăng ký** trong `build_default_mode_registry` — gửi mode này sẽ fail-closed về `normal`.

## 4. Flow phân giải

1. Client/payload gửi `mode` → `ModeRouter.resolve_requested`: không thuộc registry (hoặc mode chưa bật trong `AGENT_MODES_ENABLED`) → `None` (bỏ qua) + log warning. [09](09-chat-sessions-streaming.md) gọi hàm này **đầu tiên** vì mode nằm trong fingerprint idempotency/cache. Ngay sau đó prepare tính **effective mode một lần** (`resolve_turn_mode`): `pending_execution` → `normal`; phiên đang active → `plan`; còn lại → mode từ slash command đã resolve (`merge_command_mode`, ví dụ `/plan`) hoặc picker mode. Effective mode này dùng thống nhất cho scope gate, followup, semantic cache, run metadata và idempotency validation.
2. Runtime: `resolve_for_state(state)` — có sẵn `mode_snapshot` thì dùng; không thì ưu tiên `state.agent_mode/mode` → `session_mode` → settings `AGENT_DEFAULT_MODE` → `normal`.
3. `ModeRegistry.get`: mode lạ → warning + NORMAL (fail-closed cả hai tầng).
4. `ModeSnapshot` (gồm `loop_strategy`, `stages`, `tools_used`, `budget_profile`, `approval_gates`, `memory_profile`) là thứ [10](10-agent-runtime.md) đọc để dispatch — sửa mode là sửa snapshot này, không sửa rải rác trong loop.

## 5. Invariants / gotchas

- Muốn thêm mode: (1) thêm enum nếu cần, (2) đăng ký factory trong `build_default_mode_registry`, (3) thêm vào `AGENT_MODES_ENABLED` (settings) — thiếu bước 3 thì mode không bao giờ dùng được, và `normal` luôn được đăng ký bất kể cấu hình.
- `tools_used` trong định nghĩa là **khai báo để hiển thị/kiểm chứng**, không tự nó chặn tool: việc chặn thật nằm ở mount/registry của [14](14-agent-tools.md) + strategy dispatch ở [10](10-agent-runtime.md). Đừng tưởng sửa danh sách này là xong gating.
- Budget của mode (`BudgetProfile`) ghi đè mặc định toàn cục trong lượt đó: đổi budget hiển thị ở đây phải khớp nơi tiêu thụ (`runtime/loop_context`, [14](14-agent-tools.md) `tool_calling`).
- **Plan bền theo phiên (pattern deepseek):** plan mode là trạng thái ghi trong metadata của phiên (`plan.active`, `plan.doc`, `plan.pending_execution`) — bật/tắt qua `PUT /chat-sessions/{id}` với `plan_active`, duyệt qua `POST /chat-sessions/{id}/plan/approve`. Khi phiên đang active, *mọi* lượt chat đều bị ép về mode `plan` ở prepare ([09](09-chat-sessions-streaming.md)): planner chạy với goal cũ + góp ý của lượt hiện tại gắn vào directive, bản plan mới được lưu xuống metadata (tăng `revision`, giữ `goal`) và lượt kết thúc bằng `execution_mode=plan_presented` — không còn broker chặn lượt. Tạo plan **mới** (chưa có doc) phải qua scope gate theo policy của project như mode Thường; sửa/đánh giá plan hiện tại là meta-exception không qua gate. Lượt grounded đầu tiên sau khi duyệt nhận toàn văn plan đã duyệt qua directive đúng một lần (cờ `pending_execution` bị tiêu thụ trong cùng transaction tạo run); các lượt plan/plan-execution không qua semantic cache. Tên plan do node LLM đặt (`agent.plan_title`); bản đầu không có hậu tố phiên bản, từ bản sửa thứ hai mới thêm `v{revision}`, filename slug hoá từ tên đó. Chat chỉ hiện brief ngắn (tiêu đề + mục tiêu + hạng mục chính + câu dẫn tới file), toàn văn chỉ nằm trong tài liệu plan; thẻ settled cuối lượt tự mở tài liệu đó khi người dùng bấm Mở (không auto-open right-panel). Vòng đời plan được ghi vào `session_events` (`plan.presented` kèm toàn văn + `loop.stage` cho planner (`facets`/`source`) và node đặt tên (`stage=plan_title`, source `llm|reused|fallback`) + `loop.model_request`/`loop.round` chỉ khi node đặt tên thật sự gọi LLM, `plan.approved`, `plan.mode_changed`) để loop trace và việc khôi phục có nguồn truy vết; `metadata.plan` là projection đọc nhanh, kèm `history` tối đa 20 revision đã sửa. Khi phiên có plan doc, snapshot plan (title/status/revision/goal/toàn văn, cắt ở 8000 ký tự) được prepare dựng một lần và tiêm vào ngữ cảnh của **mọi mode** (free-loop: system message; grounded: finalizer + facet compose) bất kể cờ active — active chỉ quyết định ép plan mode/revision, không quyết định model có thấy plan hay không.
- **Ma trận mode × slash (như đã triển khai):** picker `normal`/`chat`/`sac` + `/plan` → effective `plan` (tạo plan mới phải qua scope gate như mode Thường; sửa plan có doc sẵn là meta-exception không qua gate và giữ revision lineage qua `plan_doc_existing` khi command mode resolve ra `plan`); picker `plan` + `/plan` → giữ `plan` (lệnh bị lọc khỏi tập resolved vì `applicable_modes` không chứa `plan`, lineage khi đó dựa vào cờ active); phiên active thắng picker/command; lượt tiêu thụ `pending_execution` thắng tất cả về `normal`. Lệnh beta và `/sac` không bao giờ lọt vào tập lệnh gửi được.
- **Journal là nguồn sự thật của plan state; metadata chỉ là cache đọc nhanh:** `fold_plan_events` (thuần hàm trong `plan.py`) gập tối đa 50 `plan.*` events gần nhất theo `seq` thành `{doc, active, pending_execution}` — `plan.presented` (có content) đặt draft + active, `plan.approved` đặt approved + pending, `plan.mode_changed` chỉ đổi cờ active, `plan.execution_started` (ghi ở [09](09-chat-sessions-streaming.md) prepare trong cùng transaction tiêu thụ `pending_execution`) tắt pending; presented thiếu content (payload bị archive lạnh cắt) bị bỏ qua. `reconcile_plan_state` đối chiếu fold với metadata mỗi prepare: fold revision lớn hơn và có content →adopt fold; metadata revision lớn hơn → giữ metadata (crash-window giữa persist và journal append); cùng revision → giữ doc của metadata và áp dụng các lifecycle events sau presented (`approved`/`execution_started`/`mode_changed` cùng revision) theo seq. State được adopt được ghi ngược vào metadata ngay trong prepare (best-effort, lỗi không chặn lượt). Directive sửa plan giờ chỉ gồm goal + góp ý (không tiêm toàn văn plan hiện tại — doc cũ vẫn qua `plan_doc_existing` cho goal/title); doc lưu thêm `facets` đã lọc, và khi planner của lượt sửa chỉ trả facets dạng bước/noise thì presentation fallback sang `facets` của doc cũ (qua `resolve_plan_facets`). Lượt `plan_presented` vẫn chạy memory extraction ([10](10-agent-runtime.md)) với một turn-summary thật từ goal + brief.
- Preferences user cũng có thể đặt mode mặc định ([02](02-auth-users-settings.md) `ModePreference`) — validate qua registry này.

## 6. Liên kết graph

- **Upstream**: [09](09-chat-sessions-streaming.md) (resolve lúc prepare), [02](02-auth-users-settings.md) preferences, [12](12-agent-slash-commands.md) (command đề xuất `mode`).
- **Downstream**: [10](10-agent-runtime.md) dispatch đọc snapshot; [13](13-agent-steps.md) stages; [14](14-agent-tools.md) tools_used.

## 7. Test liên quan

`tests/test_agent_mode_wiring.py`, `tests/test_agent_plan_mode.py`, `tests/test_capability_routing.py`
