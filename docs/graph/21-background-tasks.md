# 21 — Background Tasks (Celery)

> Việc chạy nền: ingestion document (retry + dead-letter), lưu/dọn semantic cache, consolidation + resync vector memory, và vòng đời session-events (backfill/archive lạnh/purge). Celery app ở [01](01-bootstrap-config.md); file này là các task nghiệp vụ.
> ← INDEX: [README.md](README.md)

## 1. Việc của node này

- Node này **làm**: thực thi các việc bền/định kỳ ngoài request: ingestion, cache, memory, event lifecycle.
- Node này **không làm**: xử lý request trực tiếp — task chỉ được enqueue bởi service của domain sở hữu; logic nằm ở service/pipeline của domain, task là vỏ mỏng bọc retry/DLQ.

## 2. File chính

| File | Vai trò | Task / Entry quan trọng |
|---|---|---|
| `app/tasks/ingestion_tasks.py` | Ingestion nền: chạy pipeline ([04](04-ingestion.md)), reembed chunk lỗi, dead-letter queue | `ingest_document`, `reembed_failed_chunks`, `process_dead_letter_queue`, `record_dead_letter`, `DatabaseTask` |
| `app/tasks/chat_tasks.py` | Semantic cache: lưu sau trả lời + dọn orphan định kỳ ([09](09-chat-sessions-streaming.md)) | `save_semantic_cache`, `cleanup_semantic_cache_orphans` |
| `app/tasks/memory_tasks.py` | Memory nền: consolidation theo user, resync vector, purge events quá hạn ([15](15-memory.md)) | `consolidate_user_memory_task`, `resync_memory_vector_task`, `purge_memory_events_task` |
| `app/tasks/session_event_tasks.py` | Vòng đời events: backfill từ messages cũ, archive lạnh, purge payload quá hạn ([09](09-chat-sessions-streaming.md)) | `backfill_session_events_task`, `archive_cold_session_events_task`, `purge_session_event_payloads_task` |
| `app/tasks/celery_app.py` | Định nghĩa app/queue — thuộc [01](01-bootstrap-config.md) | `celery_app` |

## 3. Flow điển hình

```
Upload (04) → IngestionService.enqueue → Celery queue (CELERY_INGESTION_QUEUE)
→ ingest_document (bind, DatabaseTask) → IngestionPipeline (04)
  ├─ lỗi tạm thời → retry backoff (max_retries=3) — PipelineState giúp chạy tiếp đúng step
  └─ lỗi cục bộ (embed) → record_dead_letter → process_dead_letter_queue xử lý sau
Trả lời xong (09) → save_semantic_cache (async, lỗi không làm hỏng lượt)
Định kỳ → memory consolidation/resync/purge, session-event archive/purge
```

- Chạy eager trong test/dev bằng `CELERY_TASK_ALWAYS_EAGER` (xem [01](01-bootstrap-config.md)) — nhiều test dựa vào việc task chạy đồng bộ khi bật cờ này.
- `DatabaseTask` là base lo session/UoW cho các task chạm DB: task mới chạm DB nên kế thừa nó thay vì tự mở session.

### Lịch chạy định kỳ (`beat_schedule` trong `app/tasks/celery_app.py`)

| Task | Lịch | Việc |
|---|---|---|
| `chat_tasks.cleanup_semantic_cache_orphans` | mỗi 86400s (24h) | Dọn mục semantic-cache mồ côi trong Qdrant ([09](09-chat-sessions-streaming.md)) |
| `memory_tasks.purge_memory_events_task` | mỗi 86400s (24h) | Purge `memory_events` quá `MEMORY_EVENT_RETENTION_DAYS` ([15](15-memory.md)) |
| `session_event_tasks.backfill_session_events_task` | mỗi 3600s (1h) | Backfill `session_events` còn thiếu từ messages cũ |
| `session_event_tasks.archive_cold_session_events_task` | hằng ngày 00:00 (`crontab(hour=0)`) | Archive events lạnh quá `SESSION_EVENT_COLD_AFTER_DAYS` |
| `session_event_tasks.purge_session_event_payloads_task` | hằng ngày 01:00 (`crontab(hour=1)`) | Purge payload events quá `SESSION_EVENT_PAYLOAD_RETENTION_DAYS` |

Mặc định đi kèm: retry delay 60s, tối đa 3 lần retry, backoff tới 600s có jitter; worker concurrency 4, prefetch 1; kết quả task hết hạn sau 3600s. Muốn đổi lịch: sửa `beat_schedule` trong `celery_app.py` ([01](01-bootstrap-config.md)) — không khai báo lịch ở nơi khác.

## 4. Invariants / gotchas

- Task phải **idempotent**: ingestion resume theo `PipelineState` ([04](04-ingestion.md)), memory resync xoá-ghi lại vector theo memory_id — enqueue trùng không được tạo dữ liệu trùng.
- Retry chỉ cho lỗi tạm thời: lỗi nghiệp vụ (file hỏng, quota) ghi dead-letter/đánh dấu FAILED rồi dừng, đừng retry vô hạn.
- Task nền không có request context: user/project lấy từ payload task (id), không lấy từ thread-local của web.
- Beat/định kỳ dọn dẹp (cache orphan, purge) chạy độc lập với traffic: tắt worker là rác tích lũy chứ không vỡ chức năng chính — theo dõi bằng metrics ở [18](18-observability-audit.md).

## 5. Liên kết graph

- **Upstream**: [04](04-ingestion.md) (ingestion), [09](09-chat-sessions-streaming.md) (cache + lifecycle), [15](15-memory.md) (consolidation enqueue từ extractor/service).
- **Downstream**: các pipeline/service của domain tương ứng; Redis broker ([01](01-bootstrap-config.md)).

## 6. Test liên quan

`tests/test_ingestion_state_machine.py`, `tests/test_ingestion_reconciliation.py`, `tests/test_semantic_cache.py`, `tests/test_memory_consolidator.py`, `tests/test_session_event_lifecycle.py`
