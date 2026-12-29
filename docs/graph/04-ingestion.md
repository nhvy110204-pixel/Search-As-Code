# 04 — Ingestion Pipeline

> Đưa một file tải lên thành tri thức truy xuất được: virus-scan → parse → summary → chunk → dedup → enrich → embed (DB + Qdrant) → link → finalize, có broadcast tiến độ qua Redis và chạy nền bằng Celery.
> ← INDEX: [README.md](README.md)

## 1. Việc của node này

- Node này **làm**: nhận upload (đơn/lô), tạo `IngestionTask`, chạy pipeline 9 handler theo `PipelineState` (resume được từng bước), phát sự kiện tiến độ (`STEP_METADATA`: phần trăm + bounded + ước lượng thời gian), retry/embed-fail → dead-letter, reindex document/project.
- Node này **không làm**: nội dung parse (ở [05](05-parsing.md)), thuật toán embedding/Qdrant (ở [06](06-embeddings-vectorstore.md)) — chỉ điều phối chúng.

## 2. File chính

| File | Vai trò | Entry quan trọng |
|---|---|---|
| `app/services/rag/ingestion/ingestion_service.py` | Cổng nghiệp vụ: validate file, quota, tạo task+document, enqueue Celery, reindex, thống kê project | `IngestionService` |
| `app/api/controllers/ingestion.py` | `POST /upload`, `POST /upload-batch`, `GET /events` (SSE), `GET /status/{task_id}`, cancel, reindex | `upload_document`, `stream_ingestion_events`, `reindex_document` |
| `app/rag/ingestion/ingestion_pipeline.py` | Điều phối 9 handler, `STEP_METADATA`, broadcast Redis (`publish_ingestion_event`), kiểm tra cancelled | `IngestionPipeline.execute_async` |
| `app/rag/ingestion/pipeline_state.py` | Trạng thái từng step lưu trong document metadata | `PipelineState`, `StepState` |
| `app/rag/ingestion/interfaces.py` | Interface các provider mà handler dựa vào | `IParseProvider`, `ISummarizerProvider`, `IEmbeddingProvider`, `IVectorStoreAdapter` |
| `app/rag/ingestion/constants.py` | Hằng số pipeline | — |
| `app/rag/ingestion/handlers/virus_scan_handler.py` | Kiểm tra MIME/kích thước/bảo mật đầu vào | `virus_scan_handler` |
| `app/rag/ingestion/handlers/parse_handler.py` | Gọi [05](05-parsing.md) `ParseService`, lưu parse metadata + nén dữ liệu lớn | `parse_handler` |
| `app/rag/ingestion/handlers/summary_handler.py` | Sinh summary bằng LLM qua [08](08-llm-provider-gateway.md) gateway (document-level + chunk summary) | `summary_handler` |
| `app/rag/ingestion/handlers/chunk_handler.py` | Cắt chunk theo cấu trúc block (`SemanticChunker`), gán metadata trang/crop/ảnh | `chunk_handler`, `SemanticChunker` |
| `app/rag/ingestion/handlers/dedup_handler.py` | Khử trùng chunk bằng Blake3 hash | `dedup_handler` |
| `app/rag/ingestion/handlers/enrich_handler.py` | Bổ sung ngữ cảnh tài liệu vào từng chunk | `enrich_handler` |
| `app/rag/ingestion/handlers/embed_handler.py` | Embed vector + upsert Qdrant, retry từng batch/single, payload Qdrant | `embed_handler`, `_upsert_qdrant_with_retry` |
| `app/rag/ingestion/handlers/link_handler.py` | Tạo `document_chunk_links` (cây tri thức) | `link_handler` |
| `app/rag/ingestion/handlers/finalize_handler.py` | Đóng gói: trạng thái READY, dọn pipeline state tuỳ cấu hình, cập nhật Qdrant nếu cần | `finalize_handler` |
| `app/rag/ingestion/quality_gate.py` | Chấm chất lượng parse: giữ nguyên / sửa / leo thang engine | `evaluate_parse_quality`, `QualityAssessment`, `EscalationAction` |
| `app/rag/ingestion/handlers/__init__.py` | Export 9 handler | — |
| `app/models/ingestion_task.py` | Bảng `ingestion_tasks` | `IngestionTask` |
| `app/repositories/ingestion_task.py` | Repository task + cập nhật tiến độ | `IngestionTaskRepository` |
| `app/schemas/dto/ingestion.py` | DTO upload/progress/reindex/stats | `IngestionProgressEventDTO`, `DocumentUploadResponse` |

Chạy nền: xem [21](21-background-tasks.md) — `app/tasks/ingestion_tasks.py` (`ingest_document`, `record_dead_letter`, `process_dead_letter_queue`, `reembed_failed_chunks`).

## 3. Flow

```
POST /upload → IngestionService (validate + quota + tạo task/document)
  → Celery ingest_document → IngestionPipeline.execute_async
  → virus_scan → parse → summary → chunk → dedup → enrich → embed → link → finalize
  → mỗi step: cập nhật DB task progress + broadcast Redis → FE nhận qua GET /events (SSE)
```

- Handler nào xong được ghi vào `PipelineState`; task chạy lại (retry/crash) bỏ qua step đã xong — đây là cơ chế resume, đừng phá khóa trạng thái này.
- Lỗi parse kém chất lượng: `quality_gate.evaluate_parse_quality` quyết định `EscalationAction` (thử engine khác) trước khi chunk.
- Embed lỗi cục bộ: ghi dead-letter để `process_dead_letter_queue` xử lý sau, pipeline không chết cả document.

## 4. Dữ liệu & trạng thái

- `DocumentStatus` + `IngestionTaskStatus` ([19](19-data-layer.md)) tiến theo `STEP_METADATA` trong `ingestion_pipeline.py` — đổi thứ tự handler phải sửa cả bảng này + `pipeline_state`.
- Chunk ghi vào DB ([03](03-projects-documents.md)) **và** Qdrant ([06](06-embeddings-vectorstore.md)); hai nơi phải nhất quán document_id/chunk_id.

## 5. Invariants / gotchas

- Cancel: pipeline kiểm tra task `CANCELLED` ở ranh giới step — handler mới thêm phải tôn trọng điểm kiểm tra này.
- Broadcast Redis là best-effort (try/except im lặng): FE mất event thì poll `/status/{task_id}` — đừng dựa vào event để đồng bộ dữ liệu.
- Summary gọi LLM **thật** qua [08](08-llm-provider-gateway.md): đổi model provider ảnh hưởng cả ingestion. Dùng route mặc định của hệ thống, không dùng BYOK của user bất kỳ.
- Reindex = chạy lại pipeline trên document cũ; phải dọn vector cũ trong embed/finalize, nếu không Qdrant có bản trùng.

## 6. Liên kết graph

- **Upstream**: [03](03-projects-documents.md) document; [21](21-background-tasks.md) Celery kích hoạt; [01](01-bootstrap-config.md) settings.
- **Downstream**: [05](05-parsing.md) parse; [06](06-embeddings-vectorstore.md) embed/Qdrant; [08](08-llm-provider-gateway.md) summary; [19](19-data-layer.md) enums/models.

## 7. Test liên quan

`tests/test_ingestion_state_machine.py`, `tests/test_ingestion_reconciliation.py`, `tests/test_parse_handler.py`, `tests/test_page_aware_ingestion_metadata.py`
