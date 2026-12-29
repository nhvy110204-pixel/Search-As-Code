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
| `app/services/agent/modes/plan.py` | Dựng văn bản kế hoạch (mục tiêu + facets + bước chạy) để plan-gate hiển thị | `build_plan_document` |
| `app/services/agent/modes/__init__.py` | Export contract/registry/router | — |

## 3. Bốn mode hiện hành (registry.py)

| Mode | Strategy | Stages tóm tắt | Đặc điểm |
|---|---|---|---|
| `normal` ("Tài liệu") | `SIMPLE_PIPELINE` | planner → finalizer → citation_validator → memory_extractor | Grounded QA trên tài liệu, **không chạy code**. Có facet-pipeline bên dưới ([14](14-agent-tools.md)) |
| `chat` ("Thường") | `FREE_LOOP` | model_loop | Model tự quyết gọi tool hay trả lời; cổng `ask_user`; budget 8 turns/10 tool calls |
| `plan` ("Plan") | `PLAN_GATED_LOOP` | planner → **plan_gate** → reasoner → executor → ... → memory_extractor | Hiện kế hoạch, chờ duyệt (`approval_gates=("plan_review",)`), từ chối thì dừng |
| `sac` ("SaC") | `AGENT_LOOP` (kế thừa normal + sandbox) | như legacy normal + `sandbox.exec` | Reasoner viết code SDK chạy sandbox ([17](17-guardrails-sandbox.md)); cổng duyệt `sandbox_exec`; fallback `direct_rag_fallback` |

`deep_research` có trong enum `AgentMode` nhưng **chưa đăng ký** trong `build_default_mode_registry` — gửi mode này sẽ fail-closed về `normal`.

## 4. Flow phân giải

1. Client/payload gửi `mode` → `ModeRouter.resolve_requested`: không thuộc registry (hoặc mode chưa bật trong `AGENT_MODES_ENABLED`) → `None` (bỏ qua) + log warning. [09](09-chat-sessions-streaming.md) gọi hàm này **đầu tiên** vì mode nằm trong fingerprint idempotency/cache.
2. Runtime: `resolve_for_state(state)` — có sẵn `mode_snapshot` thì dùng; không thì ưu tiên `state.agent_mode/mode` → `session_mode` → settings `AGENT_DEFAULT_MODE` → `normal`.
3. `ModeRegistry.get`: mode lạ → warning + NORMAL (fail-closed cả hai tầng).
4. `ModeSnapshot` (gồm `loop_strategy`, `stages`, `tools_used`, `budget_profile`, `approval_gates`, `memory_profile`) là thứ [10](10-agent-runtime.md) đọc để dispatch — sửa mode là sửa snapshot này, không sửa rải rác trong loop.

## 5. Invariants / gotchas

- Muốn thêm mode: (1) thêm enum nếu cần, (2) đăng ký factory trong `build_default_mode_registry`, (3) thêm vào `AGENT_MODES_ENABLED` (settings) — thiếu bước 3 thì mode không bao giờ dùng được, và `normal` luôn được đăng ký bất kể cấu hình.
- `tools_used` trong định nghĩa là **khai báo để hiển thị/kiểm chứng**, không tự nó chặn tool: việc chặn thật nằm ở mount/registry của [14](14-agent-tools.md) + strategy dispatch ở [10](10-agent-runtime.md). Đừng tưởng sửa danh sách này là xong gating.
- Budget của mode (`BudgetProfile`) ghi đè mặc định toàn cục trong lượt đó: đổi budget hiển thị ở đây phải khớp nơi tiêu thụ (`runtime/loop_context`, [14](14-agent-tools.md) `tool_calling`).
- Preferences user cũng có thể đặt mode mặc định ([02](02-auth-users-settings.md) `ModePreference`) — validate qua registry này.

## 6. Liên kết graph

- **Upstream**: [09](09-chat-sessions-streaming.md) (resolve lúc prepare), [02](02-auth-users-settings.md) preferences, [12](12-agent-slash-commands.md) (command đề xuất `mode`).
- **Downstream**: [10](10-agent-runtime.md) dispatch đọc snapshot; [13](13-agent-steps.md) stages; [14](14-agent-tools.md) tools_used.

## 7. Test liên quan

`tests/test_agent_mode_wiring.py`, `tests/test_agent_plan_mode.py`, `tests/test_capability_routing.py`
