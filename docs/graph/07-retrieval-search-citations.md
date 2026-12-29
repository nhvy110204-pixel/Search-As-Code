# 07 — Retrieval, Search API, Citations & Source Preview

> Tìm đúng đoạn tài liệu cho câu hỏi: hybrid (vector + lexical, RRF), rerank bằng cross-encoder, gom bằng chứng thành citations đã kiểm chứng, và render trang tài liệu để người dùng bấm vào trích dẫn xem gốc.
> ← INDEX: [README.md](README.md)

## 1. Việc của node này

- Node này **làm**: truy xuất hybrid + rerank cho cả API search lẫn agent/SDK; quản lý bằng chứng trích dẫn (`CitationManager`/`CitationEvidenceService` — crop khớp trang, digest khớp file); render preview trang/PDF/ảnh gốc.
- Node này **không làm**: quyết định trả lời (ở [13](13-agent-steps.md)); việc gọi truy xuất từ agent đi qua SDK của [16](16-sac-sdk-runner.md), node này là lõi bên dưới nó.

## 2. File chính

| File | Vai trò | Entry quan trọng |
|---|---|---|
| `app/services/rag/hybrid_retrieval.py` | Lexical search (DB) + vector + reciprocal rank fusion | `lexical_search`, `hybrid_search_vectors`, `reciprocal_rank_fusion` |
| `app/services/rag/reranker.py` | Cross-encoder rerank (`RERANKER_MODEL_NAME`), cache model, warmup lúc startup | `rerank_hits`, `warmup_reranker`, `SearchHit` |
| `app/services/search/search_service.py` | API search cho FE: hybrid + rerank + facet/aggregation, tôn trọng `RERANKER_ENABLED` | `SearchService` |
| `app/api/controllers/search.py` | `POST ''`/`POST /` search | `search_knowledge` |
| `app/services/rag/citation_manager.py` | Ghép hit → citation hiển thị (đánh số, lọc rerank thấp) | `CitationManager` |
| `app/services/rag/citation_evidence.py` | Bằng chứng có kiểm chứng: đối chiếu crop/trang/digest với chunk + trang đã render | `CitationEvidenceService` |
| `app/services/rag/source_preview.py` | Render trang (PDF→ảnh, text theo trang), validate crop, kiểm tra digest/asset | `SourcePreviewService`, `VisualAssetStore` |
| `app/api/controllers/source_preview.py` | `GET /documents/{id}/pages/{page}`, `GET /citations/{doc}/{chunk}` (kèm crop) | `get_source_page`, `get_citation_preview` |
| `app/shared/retrieval_artifacts.py` | Ghi "retrieval artifact" xuống đĩa theo run (dùng cho spill/evidence của agent + SDK) | `begin_retrieval_artifact`, `write_retrieval_artifact` |
| `app/sdk/low_level/retrieval.py` | Facade SDK: `retrieve`/`fanout`/`outline` | `retrieve`, `fanout`, `document_outline` |
| `app/sdk/low_level/retrieval_search.py` | Lõi SDK retrieve: lọc Qdrant theo project, embed query, ghi `sdk_operation` | `retrieve`, `list_document_summaries` |
| `app/sdk/low_level/retrieval_fanout.py` | Fan-out nhiều variant query song song, giới hạn concurrency, ghi operation log | `fanout`, `fanout_detailed` |
| `app/sdk/low_level/retrieval_outline.py` | Outline tài liệu (mục lục) cho agent | `document_outline` |
| `app/schemas/dto/search.py` | DTO search: filters, facet buckets, aggregations | `SearchRequest`, `SearchResponse` |
| `app/schemas/dto/source.py` | **Hợp đồng citation dùng khắp hệ**: `SourceRefResponse`, `EvidenceRecord`, `CitationValidationResult`, crop/asset | `EvidenceRecord`, `CitationPreviewResponse` |

## 3. Flow truy xuất

```
Query → embed (06) → vector search Qdrant (lọc project/document)
      + lexical search DB → RRF fusion → rerank (cross-encoder, nếu bật)
      → hits → CitationManager/EvidenceService kiểm crop+digest
      → EvidenceRecord (dto/source.py) → agent/finalizer trích dẫn
```

- API search đi thẳng `SearchService`; agent đi qua SDK low-level ([16](16-sac-sdk-runner.md)) rồi mới xuống hybrid/rerank ở đây.
- Nguồn sự thật của trích dẫn là **chunk đã lưu + trang đã render**, không phải text LLM sinh ra: crop sai trang/digest lệch sẽ bị `CitationEvidenceService` loại (nguồn của bước citation-validate ở [13](13-agent-steps.md)).

## 4. Dữ liệu & hợp đồng

- Mọi kết quả ra ngoài đều là `EvidenceRecord`/`SourceRefResponse` với crop (trang, vùng ảnh) — FE dùng để mở preview; sửa shape này phải sửa cả FE/preview endpoint.
- Trang/ảnh gốc lấy từ parse cache của [05](05-parsing.md) theo `document_id` + kiểm `source_digest`.

## 5. Invariants / gotchas

- Rerank là tùy chọn (`RERANKER_ENABLED`) và có trần ứng viên (`RERANKER_MAX_CANDIDATES`): tắt rerank thì thứ tự kết quả đổi hẳn — regression test retrieval hay vỡ vì lý do này.
- Lọc theo `project_id` diễn ra ở tầng Qdrant/DB trước khi rerank; đừng lọc sau rerank (mất ứng viên + rò scope).
- `sdk_operation` được ghi cho mọi lần retrieve/fanout qua SDK — đây là dữ liệu telemetry Langfuse ([18](18-observability-audit.md)) và tính tiền trong sandbox ([16](16-sac-sdk-runner.md)).

## 6. Liên kết graph

- **Upstream**: [16](16-sac-sdk-runner.md) SDK, [09](09-chat-sessions-streaming.md) search API + direct-RAG fallback, [13](13-agent-steps.md) citation steps.
- **Downstream**: [06](06-embeddings-vectorstore.md) vector; [03](03-projects-documents.md) chunk/document đọc trực tiếp; [05](05-parsing.md) cache preview; [19](19-data-layer.md) `shared/retrieval_artifacts`.

## 7. Test liên quan

`tests/test_hybrid_retrieval.py`, `tests/test_retrieval_quality_gates.py`, `tests/test_retrieval_artifacts.py`, `tests/test_phase5_source_preview.py`, `tests/test_phase6_reranker_citation.py`, `tests/test_phase7_citations.py`, `tests/test_page_aware_metadata.py`
