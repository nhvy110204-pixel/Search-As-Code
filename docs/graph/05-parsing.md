# 05 — Parsing (PDF/Office → Markdown + IR)

> Biến file gốc thành `ParsedDocument` (markdown + blocks + trang + assets) bằng engine PyMuPDF4LLM, có cache theo chữ ký (signature) của parser để parse lại không tốn công vô ích.
> ← INDEX: [README.md](README.md)

## 1. Việc của node này

- Node này **làm**: chọn engine theo loại file, parse ra markdown/blocks/pages/assets, quản lý thư mục cache (`PARSE_CACHE_ROOT`) theo `ParserSignature`, phát hiện file sẵn sàng dùng lại (`lookup`/`is_ready`).
- Node này **không làm**: chunk/embed (ở [04](04-ingestion.md)); chấm chất lượng parse (ở [04](04-ingestion.md) `quality_gate.py` — node này chỉ cung cấp kết quả).

## 2. File chính

| File | Vai trò | Entry quan trọng |
|---|---|---|
| `app/rag/parsing/service.py` | Cổng vào: chọn engine, đường tắt qua cache, ghi manifest | `ParseService`, `get_parse_service` |
| `app/rag/parsing/types.py` | Kiểu kết quả dùng khắp ingestion | `ParsedDocument`, `ParserError` |
| `app/rag/parsing/signature.py` | Chữ ký parser (engine + version + config) — đổi chữ ký = cache cũ bị bỏ | `ParserSignature` |
| `app/rag/parsing/cache.py` | Thư mục cache: `source_hash_from_path`, `signature_dir`, `reserve`, `write_manifest`, `cleanup_failed`, `load_ir` | `lookup`, `is_ready`, `find_content_dir` |
| `app/rag/parsing/engines/pymupdf4llm/engine.py` | Engine thật: gọi pymupdf4llm, tách trang/block/asset, kiểm tra phiên bản package | `PyMuPDF4LLMParser` |
| `app/rag/parsing/engines/pymupdf4llm/config.py` | Config engine + resolve từ settings | `PyMuPDF4LLMConfig`, `resolve_pymupdf4llm_config` |
| `app/rag/parsing/engines/pymupdf4llm/formats.py` | Định dạng/định danh engine | — |
| `app/rag/parsing/engines/pymupdf4llm/__init__.py` | Export engine + config | — |
| `app/rag/parsing/engines/__init__.py` | Namespace engines | — |
| `app/rag/parsing/__init__.py` | Export `ParseService`/`ParsedDocument` | — |

## 3. Flow

1. [04](04-ingestion.md) `parse_handler` gọi `ParseService.parse(...)`.
2. Service tính `source_hash` của file + `ParserSignature` hiện tại → tra cache (`PARSE_CACHE_ROOT/<hash>/<signature>/`): trúng và `is_ready` → nạp IR (`load_ir`) luôn.
3. Miss → `reserve` thư mục → engine parse ra `ParsedDocument(markdown, blocks, pages, asset_dir, parser_signature)` → `write_manifest`; lỗi thì `cleanup_failed` xoá thư mục dở.
4. Preload/warmup cache ở mức vận hành: `scripts/preload_reranker.py` không liên quan node này; cache parse tự ấm dần theo usage.

## 4. Đầu ra (hợp đồng với ingestion)

`ParsedDocument`: `markdown`, `blocks` (cấu trúc cho chunker), `pages` (text theo trang — nguồn cho trích dẫn theo trang [07](07-retrieval-search-citations.md)), `asset_dir` (ảnh trích xuất), `source_hash`, `parser_signature`, `engine`, `workdir`.

## 5. Invariants / gotchas

- Đổi engine/config parse mà không đổi `ParserSignature` → cache cũ được dùng lại cho tài liệu mới parse sai. **Mọi thay đổi hành vi parse phải bump signature.**
- `ParserError` là lỗi "parse không được/không sẵn sàng" — ingestion phân biệt lỗi này với lỗi hệ thống khi quyết định retry/escalate ([04](04-ingestion.md) `quality_gate`).
- Cache nằm trên đĩa (`PARSE_CACHE_ROOT`): trong production đây là thư mục phải bền vững (volume), và [07](07-retrieval-search-citations.md) source preview đọc trang/ảnh từ cùng nguồn này — xoá cache bừa sẽ vỡ preview.

## 6. Liên kết graph

- **Upstream**: [04](04-ingestion.md) `parse_handler` (người gọi duy nhất trong app); [19](19-data-layer.md) không liên quan.
- **Downstream**: `pymupdf4llm`/`pymupdf` (thư viện ngoài); [01](01-bootstrap-config.md) settings (`PARSE_CACHE_ROOT`).

## 7. Test liên quan

`tests/test_parsing.py`, `tests/test_phase4_pdf_integration.py`, `tests/test_page_aware_metadata.py`
