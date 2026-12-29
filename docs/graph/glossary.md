# Glossary — Thuật ngữ dùng chung

> Mỗi thuật ngữ chỉ định nghĩa đầy đủ ở đúng một nơi (node sở hữu); file này là mục tra cứu một dòng, không thay thế node. Nguồn mẫu: deepseek-harness `docs/glossary.md`.
> ← INDEX: [README.md](README.md)

| Thuật ngữ | Nghĩa ngắn | Nhà (home) |
|---|---|---|
| Facet | Một hạng mục con của câu hỏi, là đơn vị truy xuất/soạn/kiểm chứng trong grounded pipeline | [13](13-agent-steps.md) planner, [14](14-agent-tools.md) facet pipeline |
| Mode snapshot | Ảnh chụp bất biến của mode đang chạy (strategy, stages, tools, budget, gates) do router cấp cho một lượt | [11](11-agent-modes.md) |
| Canonical id | Id mode đã được `ModeRouter.resolve_requested` chuẩn hoá (hợp lệ hoặc `None`); là thành phần của fingerprint idempotency/cache | [11](11-agent-modes.md), dùng ở [09](09-chat-sessions-streaming.md) |
| SAC task | Đơn vị ngân sách của một lần chạy Search-as-Code: chứa trần token/cost, mọi thao tác SDK đều tính vào task | [16](16-sac-sdk-runner.md) |
| SDK operation | Một lần gọi retrieve/fanout/embed/read-spill từ code sandbox, có ghi DB để telemetry/billing | [16](16-sac-sdk-runner.md), [18](18-observability-audit.md) |
| Spill / locator | Output lớn được đổ xuống đĩa theo run thay vì nhồi vào ngữ cảnh; locator là đường dẫn đã được validate để đọc theo lát | [10](10-agent-runtime.md) spill store, [16](16-sac-sdk-runner.md) |
| Session event journal | Nhật ký sự kiện bền (`session_events`) của hội thoại — nguồn sự thật để dựng lại UI sau restart/reconnect | [09](09-chat-sessions-streaming.md) |
| Projector | Bộ chuyển journal ngược thành messages (kể cả tool calls) | [09](09-chat-sessions-streaming.md) `event_projection.py` |
| Checkpoint / compaction | Bản nén lịch sử hội thoại (checkpoint trong DB) dùng khi vượt ngân sách ngữ cảnh | [09](09-chat-sessions-streaming.md) |
| Stream run / attachment | Một lượt stream đang chạy (`chat_stream_runs`) và bộ đệm in-process gửi lại cho client reconnect | [09](09-chat-sessions-streaming.md) |
| Evidence registry | Danh mục bằng chứng đã đăng ký trong một lượt chạy, để finalizer kiểm chứng trước khi trả lời | [10](10-agent-runtime.md), `EvidenceRecord` ở [07](07-retrieval-search-citations.md) |
| Facet pipeline | Đường grounded chính: tách facet → truy xuất từng facet → soạn → kiểm chứng → lắp ráp | [14](14-agent-tools.md) |
| Free loop | Chiến lược mode chat: model tự chọn tool vòng lặp qua native tool-calling | [10](10-agent-runtime.md) `free_loop_*` |
| BYOK | Bring Your Own Key — user tự cấu hình API key LLM của mình (đã mã hoá lúc lưu), ưu tiên hơn platform key | [08](08-llm-provider-gateway.md), [02](02-auth-users-settings.md) |
| Shim | File ở tầng service chỉ re-export sang lõi `core/llm` tương ứng, giữ đường import cũ | [08](08-llm-provider-gateway.md) |
| Parser signature | Chữ ký của engine+config parse; đổi hành vi parse mà không đổi chữ ký sẽ dùng lại cache cũ | [05](05-parsing.md) |
| Dead-letter | Hàng đợi các chunk embed lỗi cục bộ để xử lý lại sau, không làm chết cả document | [04](04-ingestion.md), [21](21-background-tasks.md) |
| Runtime config vs Settings | `Settings` là cấu hình tĩnh từ `.env` (đọc lúc khởi động); runtime config là cờ động trong DB `system_configs` + Redis, đổi không cần restart | [01](01-bootstrap-config.md) |
| Stamp | Sự kiện nhẹ ghi vào `memory_events` không chặn luồng chính | [15](15-memory.md) `memory_stamps.py` |
