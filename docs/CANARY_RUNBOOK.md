# Canary Runbook — Native agent loop (`AGENT_RUNTIME_ENGINE`)

Runbook cho việc chuyển runtime chat từ engine cũ sang **native loop**
(`AgentLoopRunner` + `StreamBus` + `SACEventAdapter`) theo từng nấc, trước
khi gỡ engine cũ ở Phase 4 cleanup. Mọi ngưỡng dưới đây so sánh với baseline
24h của engine cũ trên cùng instance/loại traffic.

## 1. Cách bật flag

Engine được chọn một lần khi stream bắt đầu, từ biến môi trường của tiến
trình (`app/config/settings.py: AGENT_RUNTIME_ENGINE`), áp dụng **theo
instance** — code hiện tại chưa có cơ chế per-user/per-request:

| Mức | Cách làm |
|---|---|
| Dev/Staging | Đặt `AGENT_RUNTIME_ENGINE=native` trong env của instance, restart backend. Đây là cấu hình mặc định cho mọi môi trường dev/staging trước canary prod. |
| Prod canary (nấc 1) | 1 instance/container chạy `native`, còn lại chạy engine cũ; load balancer chia ~5% traffic vào instance canary. Gắn nhãn instance trong dashboard để tách số liệu. |
| Prod canary (nấc 2) | Tăng dần 25% → 50% → 100% instance `native` mỗi khi qua một ngày sạch số (mục 4). |
| Theo user (tùy chọn, chưa hỗ trợ) | Muốn canary theo user cần thêm allowlist nội bộ đọc từ settings/DB và truyền xuống `ChatStreamService` — không nằm trong phạm vi Phase 4; dùng canary theo instance thay thế. |

Kiểm tra nhanh sau khi bật: `GET /health` trả 200, một lượt chat thử chạy đủ
chuỗi `message.created → agent.plan → … → message.done` với id tăng dần
nghiêm ngặt và không có `message.delta` trước `agent.validating_citations`
hoàn tất.

## 2. Metrics cần theo dõi

Expose tại `/metrics` (Prometheus). Tên/label lấy từ
`app/observability/metrics.py`:

| Metric | Ý nghĩa | Cách đọc khi canary |
|---|---|---|
| `chat_streams_total{status}` | Tổng stream theo trạng thái kết thúc (`started`, `completed`, `failed`, `disconnected`) | Tách theo nhãn instance canary vs baseline. Error rate = `failed / (completed + failed)` trong cửa sổ 15 phút. |
| `chat_stream_duration_seconds{status}` | Histogram thời lượng stream | So sánh p95 của `status="completed"` giữa canary và baseline. |
| `chat_stream_time_to_first_delta_seconds` | Histogram thời gian tới `message.delta` đầu tiên | p95 canary vs baseline. Lưu ý native buffer delta tới sau citation validation nên TTFT có thể cao hơn nhẹ — chỉ là Tín hiệu đỏ khi vượt ngưỡng mục 3. |
| `chat_pipeline_stage_duration_seconds{stage}` | Thời lượng từng giai đoạn pipeline | Stage nào regress (prepare, react loop, persistence) sẽ lộ ở đây. |
| `sac_telemetry_errors_total` | Lỗi ghi telemetry/span của SaC | Canary không được sinh lỗi telemetry mới (kể cả lỗi cấu hình Langfuse host). |
| `llm_gateway_errors_total{provider,code}` | Lỗi LLM theo provider + mã lỗi | Theo dõi `code="rate_limited"`/`"timeout"`: canary không được biến lỗi provider thành refusal sai (final content dạng từ chối tăng bất thường là tín hiệu đỏ). |
| `sac_tasks_total`, `sac_sdk_calls_total` | Số SaC task và SDK call | Kiểm tra không rớt task/call so với baseline cùng traffic. |

Orphan run (không có metric riêng) kiểm tra bằng DB:

```sql
SELECT count(*) FROM chat_stream_runs
WHERE status = 'streaming'
  AND created_at < now() - interval '15 minutes';
```

## 3. Ngưỡng cảnh báo & tiêu chí rollback

Rollback ngay (về engine cũ) nếu **bất kỳ** điều kiện nào xảy ra trên
instance canary trong cửa sổ 15 phút:

- **Error rate** `failed/(completed+failed)` > **2%** tuyệt đối, hoặc cao hơn
  baseline engine cũ **> 1 điểm phần trăm**.
- **p95 `chat_stream_duration_seconds`** (completed) tăng **> 25%** so với
  baseline 24h.
- **p95 `chat_stream_time_to_first_delta_seconds`** tăng **> 25%** so với
  baseline **hoặc** vượt **10s**.
- **Orphan run**: tồn tại run `streaming`/`running` quá 15 phút — bất kỳ
  trường hợp nào cũng phải điều tra; **> 5 orphan/giờ** thì rollback ngay
  (vi phạm bất biến "0 orphan khi disconnect/cancel/timeout/exception").
- **`sac_telemetry_errors_total`** tăng tốc bất thường so với baseline
  (telemetry recorder lỗi hàng loạt = mất khả năng quan sát, coi như lỗi nghiêm trọng).
- Xuất hiện `message.delta` trước khi citation validation pass, hoặc nội
  dung draft chưa xác minh đến được client (lỗi thuộc nhóm correctness —
  rollback ngay, không chờ đủ cửa sổ đo).

### Quy trình rollback

1. Đặt lại `AGENT_RUNTIME_ENGINE=langgraph` trên instance canary (trước
   cleanup Phase 4) và restart instance; xác nhận `/health` 200 và một lượt
   chat thử bình thường.
2. Kiểm tra orphan theo truy vấn mục 2; các run kẹt phải được settle về
   `disconnected`/`failed` bởi handler hiện có — nếu còn kẹt, ghi lại run id
   phục vụ post-mortem.
3. Sau Phase 4 cleanup (engine cũ đã gỡ): rollback = `git revert` commit
   cleanup rồi redeploy. Phase 4 **không xóa bảng/migration nào** nên
   rollback bằng revert là an toàn về dữ liệu; không cần chạy migration ngược.

## 4. Quy trình 3–7 ngày

- **Ngày 0 (staging):** đặt `native` mặc định ở dev/staging; chạy full test
  suite, parity/chaos (`tests/test_parity_native_langgraph.py`,
  `tests/test_chaos_phase4.py`), golden SSE, và load test với nhiều user
  stream song song (kiểm tra slot giới hạn, không rò rỉ session DB/Redis).
- **Ngày 1:** prod canary ~5% (1 instance). Theo dõi metrics mục 2 theo
  ca; ghi baseline canary.
- **Ngày 2–3:** nếu không vi phạm ngưỡng mục 3, tăng lên 25% → 50%.
  Mỗi nấc giữ tối thiểu 1 ngày trọn.
- **Ngày 4–7:** 100% instance `native`. Chỉ khi đủ 3 ngày liên tiếp sạch
  số liệu trên mọi nấc mới flip mặc định trong code và gỡ engine cũ
  (Phase 4 cleanup) kèm commit riêng để revert được.

## 5. Checklist trước khi flip default

- [ ] Parity + chaos pass 100% (`test_parity_native_langgraph.py`,
      `test_chaos_phase4.py`).
- [ ] Golden SSE contract pass trên engine native với fixture không đổi
      (`tests/test_sse_contract_golden.py`, `tests/fixtures/sse/sac_success.json`).
- [ ] 3 ngày canary liên tiếp: error rate, p95 duration, p95 TTFT không
      vượt ngưỡng mục 3; orphan run = 0.
- [ ] `sac_telemetry_errors_total` không phát sinh lỗi mới; Langfuse host
      cấu hình đúng (không còn export 404).
- [ ] Load test nhiều stream song song đạt (không chặn event loop, slot
      sandbox nhả đúng khi cancel).
- [ ] Đã chuẩn bị sẵn lệnh rollback (env flag trước cleanup / `git revert`
      sau cleanup) và người trực theo dõi trong 24h đầu sau flip.

## 6. Giới hạn đã biết của native loop (chấp nhận khi canary)

- `message.done` dùng token accounting thô (`prompt_tokens = total_tokens`,
  `completion_tokens = 0`); không so token tuyệt đối khi đánh giá parity.
- Native phát một `message.delta` cuối sau validation thay vì stream từng
  token — TTFT có thể cao hơn đường cũ một chút; ngưỡng mục 3 đã tính điều này.
- StreamBus replay chỉ trong tiến trình (in-process); replay bền vững sau
  SSE reconnect là hạng mục riêng (`agent_session_events`), không thuộc canary này.
