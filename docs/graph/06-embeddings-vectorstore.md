# 06 — Embeddings & Vector Store (Qdrant)

> Biến text thành vector và lưu/tìm trong Qdrant: 3 collection (chunks, memories, semantic-cache), provider embedding đồng bộ/bất đồng bộ, manager chọn provider theo cấu hình.
> ← INDEX: [README.md](README.md)

## 1. Việc của node này

- Node này **làm**: cung cấp `EmbeddingService`/`EmbeddingManager` (đồng bộ + async), quản lý kết nối Qdrant (`QdrantManager`, tạo collection nếu thiếu), viết/xoá vector chunk khi ingestion/xoá tài liệu, tìm vector cho semantic cache và memory.
- Node này **không làm**: xếp hạng kết quả truy xuất (ở [07](07-retrieval-search-citations.md)); quyết định gọi LLM nào cho embedding async — mượn [08](08-llm-provider-gateway.md) gateway.

## 2. File chính

| File | Vai trò | Entry quan trọng |
|---|---|---|
| `app/core/qdrant.py` | Kết nối Qdrant + 3 collection: `QDRANT_COLLECTION_CHUNKS`, `_MEMORIES`, `_SEMANTIC_CACHE` | `QdrantManager` |
| `app/rag/embeddings/manager.py` | Chọn provider theo `EMBEDDING_PROVIDER`, cung cấp cả bản sync lẫn async | `EmbeddingManager` |
| `app/rag/embeddings/service.py` | Dịch vụ embedding dùng chung toàn app | `EmbeddingService` |
| `app/rag/embeddings/base.py` | Interface provider | `EmbeddingProvider`, `AsyncEmbeddingProvider` |
| `app/rag/embeddings/providers/async_openai_provider.py` | Provider async — embed qua [08](08-llm-provider-gateway.md) `LLMGateway` (tôn trọng key pool/retry của gateway) | `AsyncOpenAIEmbeddingProvider` |
| `app/rag/embeddings/providers/openai_provider.py` | Provider sync — gọi thẳng API embedding model, lấy key qua [08](08-llm-provider-gateway.md) key pool | `OpenAIEmbeddingProvider` |
| `app/rag/embeddings/legacy_service.py` | Shim tương thích ngược, trỏ về `service.py` | — |
| `app/rag/embeddings/__init__.py` | Export `EmbeddingService` | — |
| `app/rag/embeddings/providers/__init__.py` | Export 2 provider | — |
| `app/services/rag/document_chunk_embedding.py` | Service mức tài liệu: embed toàn bộ chunk của document + upsert/xoá theo document, dùng bởi ingestion/reindex | `DocumentChunkEmbeddingService` |
| `app/schemas/dto/chunk_embedding.py` | DTO embedding API nội bộ | `ChunkEmbeddingSearchDTO`, `ChunkEmbeddingResponseDTO` |

## 3. Flow

1. Ingestion ([04](04-ingestion.md) `embed_handler`) → `EmbeddingService`/`DocumentChunkEmbeddingService` → embed theo batch (retry ở tầng handler) → upsert Qdrant với payload chứa `document_id`/`project_id`/trang cho phép lọc theo owner.
2. Truy vấn: [07](07-retrieval-search-citations.md) embed câu hỏi (async provider) → tìm vector trong collection chunks có lọc `project_id`/`document_id`.
3. Xoá tài liệu ([03](03-projects-documents.md)): xoá point theo `document_id` trong payload.
4. Memory ([15](15-memory.md)) và semantic cache ([09](09-chat-sessions-streaming.md)) dùng 2 collection riêng — **đừng trộn collection**.

## 4. Cấu hình then chốt

`EMBEDDING_MODEL_NAME`, `EMBEDDING_DIMENSION`, `EMBEDDING_PROVIDER`, `QDRANT_URL`, `QDRANT_API_KEY`, 3 tên collection. Đổi model/dimension = phải tạo lại collection (vector cũ không tương thích) và re-embed toàn bộ.

## 5. Invariants / gotchas

- Payload Qdrant là nơi giữ **phân quyền theo project** lúc truy xuất: thiếu `project_id` trong payload là rò dữ liệu giữa các project.
- Hai provider khác đường gọi (sync qua key-pool trực tiếp, async qua gateway): hành vi retry/ĐBYOK khác nhau — khi sửa lỗi embedding-rate-limit phải kiểm tra cả hai.
- `legacy_service.py` chỉ là shim; code mới import từ `service.py`.

## 6. Liên kết graph

- **Upstream**: [04](04-ingestion.md), [07](07-retrieval-search-citations.md), [09](09-chat-sessions-streaming.md) (semantic cache), [15](15-memory.md).
- **Downstream**: Qdrant (ngoài); [08](08-llm-provider-gateway.md) gateway/key-pool cho embedding; [01](01-bootstrap-config.md) settings.

## 7. Test liên quan

`tests/test_hybrid_retrieval.py`, `tests/test_ingestion_state_machine.py` (embed handler), `tests/test_semantic_cache.py`
