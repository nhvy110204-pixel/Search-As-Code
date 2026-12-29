# 03 — Projects & Documents

> CRUD project/document/chunk, preview/mở tài liệu, xoá đồng bộ cả DB lẫn Qdrant + cache. Đây là "kho tài liệu" mà [04](04-ingestion.md) nạp vào và [07](07-retrieval-search-citations.md) truy xuất ra.
> ← INDEX: [README.md](README.md)

## 1. Việc của node này

- Node này **làm**: quản lý vòng đời project và tài liệu (tạo, danh sách, sửa, xoá đơn/lô/theo tên file), đọc chunk theo document, preview trang tài liệu.
- Node này **không làm**: parse/embed tài liệu (làm ở [04](04-ingestion.md)); tìm kiếm ngữ nghĩa (ở [07](07-retrieval-search-citations.md)). Xoá ở đây phải dọn vector Qdrant chứ không chỉ xoá row DB.

## 2. File chính

| File | Vai trò | Entry quan trọng |
|---|---|---|
| `app/api/controllers/project.py` | `POST/GET ''` + `GET/PUT/DELETE /{id}` project | `create_project`, `delete_project` |
| `app/api/controllers/document.py` | CRUD document, `GET /check-filename`, `GET /{id}/preview`, xoá theo filename, xoá lô | `create_document`, `delete_document`, `batch_delete_documents` |
| `app/api/controllers/document_chunk.py` | Đọc chunk: `GET /{chunk_id}`, `GET /?document_id=` | `get_document_chunk`, `list_document_chunks` |
| `app/services/project/project_service.py` | Nghiệp vụ project + giới hạn số document/project theo gói ([01](01-bootstrap-config.md) `plans.py`) | `ProjectService` |
| `app/services/document/document_service.py` | Nghiệp vụ document; **xoá** document: DB + Qdrant (`QDRANT_COLLECTION_CHUNKS`) + semantic cache | `DocumentService` |
| `app/services/document/document_chunk.py` | Đọc chunk cho API/agent | `DocumentChunkService` |
| `app/models/project.py` | Bảng `projects` | `Project` |
| `app/models/document.py` | Bảng `documents` + `document_chunks` (cùng file) | `Document`, `DocumentChunk` |
| `app/models/document_chunk_link.py` | Bảng `document_chunk_links` (lien kết cây tri thức sau ingestion) | `DocumentChunkLink` |
| `app/repositories/project.py` | Repository project (kèm thống kê session/document liên quan khi xoá) | `ProjectRepository` |
| `app/repositories/document.py` | Repository document | `DocumentRepository` |
| `app/repositories/document_chunk.py` | Repository chunk lớn nhất node: đọc chunk + crop/assets cho source preview | `DocumentChunkRepository` |
| `app/repositories/document_chunk_link.py` | Repository link chunk | `DocumentChunkLinkRepository` |
| `app/schemas/dto/project.py` | DTO project | `ProjectResponse`, `ProjectListResponse` |
| `app/schemas/dto/document.py` | DTO document + preview + batch delete | `DocumentResponse`, `DocumentPreviewResponse` |
| `app/schemas/dto/document_chunk.py` | DTO chunk, validate crop (`_validate_crop` dùng cho citation crop) | `DocumentChunkResponse` |

## 3. Flow

1. Tạo document qua upload ([04](04-ingestion.md) `POST /ingestion/upload`) → document ở trạng thái chờ, ingestion xử lý → `READY`.
2. Đọc tài liệu: FE/agent lấy chunk qua `document_chunk` repo hoặc preview qua [07](07-retrieval-search-citations.md) `source_preview`.
3. Xoá project/document: service xoá row + vector Qdrant theo `document_id` payload + invalidate semantic cache ([09](09-chat-sessions-streaming.md)) để tránh trả kết quả từ tài liệu đã xoá.

## 4. Dữ liệu

- `documents.status` dùng `DocumentStatus` ([19](19-data-layer.md) enums): vòng đời do ingestion điều khiển (`PARSING → PARSED → CHUNKING → ... → READY`).
- Chunk mang metadata trang/crop/asset (ảnh) phục vụ trích dẫn — hợp đồng chi tiết ở [07](07-retrieval-search-citations.md) (`dto/source.py`).

## 5. Invariants / gotchas

- **Xoá phải sạch cả 3 nơi**: Postgres, Qdrant, semantic cache. Thiếu một nơi sẽ sinh kết quả mồ côi (truy xuất ra tài liệu đã xoá) — lỗi kinh điển của node này.
- Giới hạn document/project theo gói nằm ở `project_service` + `plans.py`; upload chặn sớm hơn ở [04](04-ingestion.md)/[02](02-auth-users-settings.md) `quota_service`.
- `DocumentChunkRepository` đồng thời phục vụ DTO response và internal read-path cho preview — sửa query ở đây có thể phá [07](07-retrieval-search-citations.md).

## 6. Liên kết graph

- **Upstream**: [04](04-ingestion.md) tạo/cập nhật document+chunk; [02](02-auth-users-settings.md) xác thực owner.
- **Downstream**: [06](06-embeddings-vectorstore.md) Qdrant collection chunks; [07](07-retrieval-search-citations.md) đọc chunk; [19](19-data-layer.md) base models/repositories.

## 7. Test liên quan

`tests/test_project_service_delete.py`, `tests/test_project_files_caching.py`, `tests/test_document_summary.py`
