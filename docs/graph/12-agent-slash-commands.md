# 12 — Slash Commands

> Lệnh tắt người dùng chọn kèm câu hỏi (`/explain`, `/compare`, `/find`, `/table`, `/compact`, `/sac`, `/plan`...): mỗi lệnh là một bản ghi khai báo trong một registry duy nhất — instruction chèn thêm vào prompt, chế độ trích dẫn, exhaustive, hoặc đề xuất đổi mode.
> ← INDEX: [README.md](README.md)

## 1. Việc của node này

- Node này **làm**: định nghĩa toàn bộ lệnh khả dụng (`COMMAND_REGISTRY`), lọc lệnh theo mode hiện tại và trạng thái available, gộp (merge) instruction/citation-mode/exhaustive/mode từ nhiều lệnh được chọn, và cung cấp danh sách lệnh cho FE qua API.
- Node này **không làm**: phân tích text `/...` trong câu hỏi — client gửi **danh sách id lệnh** trong payload ([09](09-chat-sessions-streaming.md) `ChatStreamRequest.commands`); áp dụng lệnh vào lượt chạy (ở [09](09-chat-sessions-streaming.md) `stream_preflight.py`); cũng không tự đổi mode — chỉ đề xuất, [11](11-agent-modes.md) router mới quyết.

## 2. File chính

| File | Vai trò | Entry quan trọng |
|---|---|---|
| `app/services/agent/commands.py` | Registry + toàn bộ logic resolve/merge/list (file duy nhất của node) | `COMMAND_REGISTRY`, `resolve_commands`, `merge_command_instructions`, `merge_command_citation_mode`, `merge_command_exhaustive`, `merge_command_mode`, `list_commands`, `command_applicable` |
| `app/api/controllers/chat.py` | `GET /commands` công khai hoá registry cho FE | `list_chat_commands` (chi tiết wiring ở [09](09-chat-sessions-streaming.md)) |
| `app/services/chat/stream_preflight.py` | Áp lệnh vào lượt: resolve theo mode, hợp nhất vào prepared stream | `_resolve_turn_commands` (ở [09](09-chat-sessions-streaming.md)) |
| `app/services/user/preferences_service.py` | Validate lệnh user được phép đặt làm mặc định | `validate_preferences_update` (ở [02](02-auth-users-settings.md)) |

## 3. Các lệnh hiện hành

| Id | available | applicable_modes | Tác dụng khi chọn |
|---|---|---|---|
| `explain` | ✅ | normal | Instruction giải thích có cấu trúc + `citation_mode=verified` |
| `compare` | ✅ | normal | Instruction so sánh bảng, trích dẫn từng hàng; `verified` |
| `find` | ✅ | normal | Liệt kê toàn bộ điều khoản liên quan; `verified` + `exhaustive=True` |
| `table` | ✅ | normal, chat | Instruction trả lời dạng bảng; citation mặc định |
| `compact` | ✅ | normal, chat, plan | Instruction rỗng — tín hiệu nén lịch sử ([09](09-chat-sessions-streaming.md) compaction) rồi trả lời tiếp. Đây là lệnh QA-like duy nhất còn hiện trong Plan mode: explain/compare/find/table ẩn ở Plan vì instruction của chúng chỉ có hiệu lực ở lượt trả lời grounded, mà lượt trình bày plan kết thúc ở planner.
| `sac` | ✅ | rỗng `()` (không áp dụng theo mode hiện tại) | Đề xuất `mode="sac"` |
| `plan` | ✅ | normal, chat, sac | Đề xuất `mode="plan"` |
| `goal`, `browser`, `debug`, `terminal` | ❌ beta | — | Hiển thị ở mục "unavailable", chọn vào sẽ bị `resolve_commands` lọc bỏ |

## 4. Flow áp dụng trong một lượt

```
payload.commands = ["explain", "find"]        ([09] ChatStreamRequest)
→ prepare_stream resolve MỘT LẦN từ sớm (trước idempotency/scope gate/cache):
  _resolve_turn_commands(commands, disabled_commands của user, picker mode)
→ resolve_commands: chỉ giữ lệnh available + applicable với picker mode
→ merge_command_instructions  → nối vào instruction của lượt (cả grounded lẫn free-loop)
→ merge_command_citation_mode → verified thắng off; không ai đặt → None (mặc định của mode)
→ merge_command_exhaustive    → any(True) = True
→ merge_command_mode          → mode đề xuất đầu tiên → tính effective mode ([11])
```

Phía FE, tập lệnh **gửi được** = available ∧ applicable với effective mode phía client (`resolveEffectiveModeId`): client strip các prefix `/<id>` khớp tập này (tối đa 3) và gửi `commands[]`; prefix còn lại giữ nguyên văn. Backend resolve lại theo picker mode — hai lớp đều đọc cùng registry này qua `GET /commands`. Nhờ đó `/plan` gõ tay hay chọn từ popup đều hoạt động từ picker `normal`/`chat`/`sac`; beta và `/sac` luôn giữ nguyên văn.

`command_applicable(def, None)` trả `True` — khi chưa biết mode (lúc list cho FE) mọi lệnh đều hiện theo `applicable_modes` khai báo.

## 5. Invariants / gotchas

- Thêm lệnh mới **chỉ cần** thêm một `CommandDefinition` vào `COMMAND_REGISTRY` + (nếu muốn) vào allowlist preferences. Không sửa preflight nếu đã dùng đúng các hàm merge hiện có.
- Lệnh `available=False` vẫn nằm trong registry để FE hiển thị "beta" — `list_commands` tách riêng hai nhóm `commands`/`unavailable`; đừng xoá chúng.
- `applicable_modes=()` (như `sac`) nghĩa là "không áp dụng cho mode hiện tại nào" — đây là cách lệnh **đổi mode** tự loại mình khỏi tập lệnh thường và chỉ được xét qua `merge_command_mode`.
- Ưu tiên merge citation: `verified` > `off` — thêm mức mới phải sửa `merge_command_citation_mode`, nếu không sẽ bị rơi về `None`.

## 6. Liên kết graph

- **Upstream**: FE qua `GET /commands` ([09](09-chat-sessions-streaming.md)); preferences mặc định ở [02](02-auth-users-settings.md).
- **Downstream**: [09](09-chat-sessions-streaming.md) preflight áp lệnh; [11](11-agent-modes.md) mode đề xuất; [13](13-agent-steps.md) `exhaustive`/citation-mode ảnh hưởng validator/finalizer.

## 7. Test liên quan

`tests/test_agent_commands.py`, `tests/test_exhaustive_evidence.py`
