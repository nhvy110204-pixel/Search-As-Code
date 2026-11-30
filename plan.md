# RAGFlash Search-as-Code Upgrade Plan

## Mục đích của tài liệu

Tài liệu này là **source of truth cho coding agent** khi nâng cấp Search-as-Code
của RAGFlash. Agent phải triển khai đúng kiến trúc 6 tầng của RAGFlash và phải
port/adapt implementation đã có trong DeepTutor, không tự viết một hệ thống
tương đương nếu DeepTutor đã có code phù hợp.

Phạm vi chính:

1. Xóa hoàn toàn Docling và parser cũ của RAGFlash.
2. Dùng parsing bridge và PyMuPDF4LLM của DeepTutor.
3. Dùng page-aware source metadata, visual asset và PDF preview của DeepTutor.
4. Dùng cross-encoder reranker của DeepTutor cho `sdk.rank()`.
5. Dùng citation/source identity của DeepTutor trong LangGraph/SaC của RAGFlash.
6. Giữ nguyên boundary của RAGFlash: SQLAlchemy, UOW, Qdrant, Celery, LangGraph,
   FastAPI và SSE.

## Nguyên tắc bắt buộc cho coding agent

### 1. Không tự phát minh lại implementation đã có trong DeepTutor

Trước khi viết code, agent phải đọc các nguồn tham khảo sau:

- [DeepTutor parsing types](../DeepTutor/deeptutor/services/parsing/types.py)
- [DeepTutor parse service](../DeepTutor/deeptutor/services/parsing/service.py)
- [DeepTutor parse cache](../DeepTutor/deeptutor/services/parsing/cache.py)
- [DeepTutor parser signature](../DeepTutor/deeptutor/services/parsing/signature.py)
- [DeepTutor PyMuPDF4LLM engine](../DeepTutor/deeptutor/services/parsing/engines/pymupdf4llm/engine.py)
- [DeepTutor PyMuPDF4LLM config](../DeepTutor/deeptutor/services/parsing/engines/pymupdf4llm/config.py)
- [DeepTutor page source model](../DeepTutor/deeptutor/services/rag/source_pages.py)
- [DeepTutor visual rendering](../DeepTutor/deeptutor/services/rag/source_visuals.py)
- [DeepTutor visual assets](../DeepTutor/deeptutor/services/rag/visual_assets.py)
- [DeepTutor reranker](../DeepTutor/deeptutor/services/rag/pipelines/llamaindex/rerank.py)
- [DeepTutor citation manager](../DeepTutor/deeptutor/agents/research/utils/citation_manager.py)
- [DeepTutor visual grounding tests](../DeepTutor/tests/services/rag/test_source_visual_grounding.py)
- [DeepTutor reranker tests](../DeepTutor/tests/services/rag/test_llamaindex_rerank.py)

Nếu behavior cần thiết chưa có trong DeepTutor, agent phải:

1. ghi rõ lý do không thể port nguyên xi;
2. giữ API/behavior gần DeepTutor nhất;
3. thêm test cho phần adapter mới;
4. không âm thầm thay đổi contract.

### 2. Không port nguyên kiến trúc ứng dụng DeepTutor

Không đưa các thành phần sau vào RAGFlash:

- DeepTutor application service/runtime;
- DeepTutor workspace/account authorization;
- DeepTutor LlamaIndex `VectorStoreIndex`;
- DeepTutor WebSocket/application event loop;
- DeepTutor knowledge-base storage resolver.

Chỉ port domain implementation cần thiết. Adapter phải dùng boundary hiện có
của RAGFlash:

```text
DeepTutor parser/source/reranker implementation
        ↓
RAGFlash Tier 5 services/tasks
        ↓
RAGFlash SQLAlchemy + UOW + Qdrant + Celery + LangGraph
```

### 3. Tuân thủ bottom-up 6-tier

Luôn làm theo thứ tự:

1. Tier 1: model, enum, migration;
2. Tier 2: DTO và filter schema;
3. Tier 3: repository;
4. Tier 4: UOW;
5. Tier 5: service, parser, task, Qdrant integration;
6. Tier 6: controller, route, SSE;
7. frontend sau khi backend contract ổn định.

Không viết controller trước rồi mới quay lại thiết kế model.

### 4. Giữ nguyên quy chuẩn code RAGFlash

Agent phải tuân thủ [backend architecture](./PROJECT_ARCHITECTURE.md):

- service boundary dùng `@service_boundary`;
- không dùng `print`;
- logger module-level;
- controller không truy cập DB trực tiếp;
- không raw SQL trong controller;
- import ở đầu file;
- không inline import trong function;
- DTO dùng `ConfigDict(from_attributes=True)`;
- không broad catch hoặc silent fallback;
- lỗi phải được log và trả ra theo convention hiện tại;
- không dùng `Any`/cast để che lỗi type nếu có thể dùng type cụ thể;
- Qdrant payload phải đầy đủ và document delete phải cleanup vector;
- deduplicate theo file hash và chunk hash.

## Contract chuẩn cần chốt trước khi code

### `ParsedDocument`

Port từ DeepTutor:

```text
markdown: str
blocks: list[dict] | None
asset_dir: Path | None
source_hash: str
parser_signature: str
engine: str
workdir: Path | None
```

Parser chỉ tạo IR này. Parser không được ghi PostgreSQL hoặc Qdrant.

### `SourceRef`

Port từ DeepTutor với field tương ứng RAGFlash:

```text
document_id
source_digest
page_index          # zero-based, theo DeepTutor
page_label
parser_signature
chunk_id/node_id
crop                # normalized [x0, y0, x1, y1], mỗi giá trị trong [0, 1]
```

API có thể dùng `page_number` one-based để thân thiện với người dùng, nhưng phải
convert rõ ràng tại một boundary duy nhất. Không trộn lẫn zero-based và one-based.

### Citation/evidence

Không triển khai `evidence_key` như thể đó là code có sẵn của DeepTutor. DeepTutor
đang dùng source identity và citation mapping dựa trên:

- citation ID;
- document/chunk identity;
- source digest;
- page index;
- crop;
- parser signature;
- ambiguity/source-changed validation.

Nếu cần fuzzy text normalization, đó là adapter mới của RAGFlash và phải được
ghi rõ trong test, không gọi là implementation có sẵn của DeepTutor.

## Kế hoạch triển khai chi tiết

### Phase 0 — Inventory và clean break

Đọc toàn bộ call site trước khi xóa:

- `app/rag/ingestion/handlers/parse_handler.py`;
- `app/rag/ingestion/handlers/chunk_handler.py`;
- `app/rag/ingestion/handlers/embed_handler.py`;
- `app/rag/ingestion/ingestion_pipeline.py`;
- `app/tasks/ingestion_tasks.py`;
- `app/services/rag/ingestion/ingestion_service.py`;
- `app/graph/nodes/citation_validator.py`;
- `app/sdk/low_level/processing.py`;
- `app/sdk/low_level/retrieval.py`.

Xóa:

- dependency `docling` trong [pyproject.toml](./pyproject.toml);
- import/config/converter Docling;
- `app/api/controllers/docling.py`;
- router Docling;
- test/mock chỉ phục vụ Docling;
- dependency EasyOCR/Torch nếu chỉ còn phục vụ Docling.

Không xóa state machine/reconciliation test nếu chúng không phụ thuộc Docling.

**Gate:**

- `rg` không còn import Docling trong source RAGFlash;
- backend import được khi Docling không cài;
- test hiện hữu không còn mock implementation cũ.

### Phase 1 — Port parsing bridge và PyMuPDF4LLM

Tạo package:

```text
app/rag/parsing/
├── __init__.py
├── types.py
├── service.py
├── cache.py
├── signature.py
└── engines/
    └── pymupdf4llm/
        ├── __init__.py
        ├── engine.py
        ├── config.py
        └── formats.py
```

Port behavior từ DeepTutor, không copy import DeepTutor vào runtime RAGFlash:

- content-addressed cache theo source hash + parser signature;
- cache hit không parse lại;
- cache corruption chỉ invalidate document bị hỏng;
- parser signature chứa engine, package version và config;
- portable image links;
- `write_images`, `image_format`, `image_dpi`;
- readiness/version validation;
- `ParserError` có message user-facing.

Dependency tối thiểu cần thêm:

```text
pymupdf
pymupdf4llm>=1.28.2
```

Chỉ thêm package khác khi code DeepTutor hoặc test chứng minh cần thiết.

### Phase 2 — Model, DTO, migration

Trong `DocumentChunk`, bổ sung metadata page-aware tương ứng DeepTutor:

- `page_index` hoặc field canonical đã thống nhất;
- `bounding_box`/`crop`;
- `asset_type`;
- `image_refs`;
- `source_digest`;
- `parser_signature`;
- `source_schema_version`.

Không lưu filesystem path nội bộ trong DTO/public event.

Thêm migration Alembic và index:

- `(document_id, page_index)`;
- `(document_id, asset_type)`;
- hash cần lookup.

DTO cần có:

- `DocumentChunkResponse`;
- `SourceRefResponse`;
- `CitationPreviewResponse`;
- filter DTO cho page/asset type.

Migration phải backward-compatible với chunk cũ; chunk cũ thiếu locator không được
giả đoán bounding box.

### Phase 3 — Repository và UOW

Bổ sung repository methods:

- `get_chunks_by_page`;
- `get_visual_chunks`;
- `get_chunks_for_citation`;
- batch insert/update metadata.

Đăng ký repository trong UOW và bảo đảm transaction PostgreSQL rollback đúng.

Qdrant và PostgreSQL không phải một transaction atomic. Dùng ingestion state:

```text
PARSED
CHUNKS_PERSISTED
QDRANT_PENDING
QDRANT_INDEXED
READY
FAILED
```

Mọi Qdrant payload phải chứa tối thiểu:

```text
document_id
project_id
chunk_id/chunk_index
content
page_index
source_digest
asset_type
```

### Phase 4 — Ingestion pipeline

Refactor pipeline thành:

```text
load source
  → DeepTutor ParseService adapter
  → quality/readiness check
  → page/asset extraction
  → visual asset publish
  → caption (nếu enabled)
  → chunk
  → PostgreSQL persist
  → embedding
  → Qdrant upsert
  → mark READY
```

`parse_handler.py` trở thành adapter/orchestrator, không còn chứa Docling logic.

Celery task phải:

- tạo/đóng DB session đúng lifecycle;
- rollback khi lỗi;
- retry chỉ cho lỗi tạm thời;
- không retry PDF hỏng/input invalid;
- checkpoint theo step;
- idempotent theo document hash/chunk hash;
- không mark READY khi Qdrant chưa đồng bộ.

### Phase 5 — Visual assets và page preview

Port từ DeepTutor:

- `VisualAssetStore`;
- asset ID;
- figure/table labels;
- multi-panel grouping;
- original-page fallback;
- source digest validation;
- `page_image`.

Preview service phải:

- authorize bằng `document_id` + project ownership;
- không nhận path từ client;
- validate page;
- validate normalized region;
- reject NaN/Infinity/negative/empty region;
- giới hạn file PDF, pixel budget và output bytes;
- xử lý encrypted/damaged PDF;
- kiểm tra source digest trước và sau render;
- trả đúng content type;
- log lỗi rõ ràng.

Endpoint:

```text
GET /api/v1/documents/{document_id}/pages/{page_number}/preview
```

Controller chỉ validate DTO, gọi service và trả response; không render PDF trực tiếp.

### Phase 6 — Reranker

Port implementation DeepTutor từ:

[`DeepTutor/deeptutor/services/rag/pipelines/llamaindex/rerank.py`](../DeepTutor/deeptutor/services/rag/pipelines/llamaindex/rerank.py)

Adapt LlamaIndex `NodeWithScore` sang RAGFlash `SearchHit`, giữ behavior:

- lazy cross-encoder load;
- bounded `OrderedDict` cache;
- lock khi load concurrent;
- stable sigmoid;
- ignore non-finite score;
- fallback first-stage khi thiếu dependency/load/scoring failure;
- warning log có context;
- candidate expansion trước rerank.

`sdk.rank()` phải:

- validate `top_k`;
- trả at most `top_k`;
- xử lý query rỗng;
- giữ `retrieval_score` và `rerank_score` riêng;
- không mutate shared hit ngoài contract;
- test concurrency/cache/failure.

### Phase 7 — Citation và LangGraph

Port citation identity/mapping từ DeepTutor `CitationManager`, nhưng lưu state theo
RAGFlash `AgentState`.

Evidence record phải chứa:

```text
evidence_id
document_id
chunk_id
source_digest
page_index
crop
parser_signature
preview_url
```

`citation_validator.py` phải kiểm tra:

1. citation ID tồn tại;
2. evidence index/ID hợp lệ;
3. document/chunk tồn tại;
4. source digest không đổi;
5. page/crop hợp lệ;
6. nguồn trùng/ambiguous không bị tự chọn;
7. retry/stop reason theo state hiện tại.

Không xóa claim một cách im lặng. Trả trạng thái rõ:

```text
SUPPORTED
PARTIALLY_SUPPORTED
UNSUPPORTED
INVALID_REFERENCE
AMBIGUOUS_REFERENCE
SOURCE_CHANGED
```

### Phase 8 — SDK retrieve và SSE

`sdk.retrieve()` hỗ trợ filter typed:

```python
filters={
    "asset_type": "diagram_image",
    "page_number": [3, 4, 5],
}
```

Filter phải được validate và translate đúng sang Qdrant payload filter.

SSE event `agent.retrieval` phải public metadata an toàn:

```text
evidence_id
document_id
chunk_id
page_number
bounding_box/crop
preview_url
source_digest
```

Không stream storage path, raw prompt, token, secret hoặc private filesystem data.

### Phase 9 — Frontend

Frontend dùng contract backend và tuân thủ [DESIGN.md](../chatbot-web-fe/DESIGN.md).

Tạo hoặc cập nhật:

- citation marker;
- evidence card;
- page preview modal;
- loading/error/expired-source state;
- dark/light mode;
- Escape close;
- keyboard navigation;
- `aria-modal`, `aria-label`;
- responsive layout.

Không hardcode API host hoặc secret trong frontend.

## Test bắt buộc

### Parser/cache

Port/adapt test từ DeepTutor:

- cache hit;
- signature change bust cache;
- failed parse restart;
- corrupted cache reparse;
- same bytes share cache;
- missing file;
- unsupported format;
- parser readiness.

### Visual grounding

Port/adapt các case trong
[test_source_visual_grounding.py](../DeepTutor/tests/services/rag/test_source_visual_grounding.py):

- image retention;
- table headers/units/notes;
- multi-panel group;
- vector/sparse caption → original page;
- crop;
- same label in two documents → ambiguity;
- wrong page;
- wrong source hash;
- invalid region;
- source changed during render.

### Reranking

Port/adapt các case trong
[test_llamaindex_rerank.py](../DeepTutor/tests/services/rag/test_llamaindex_rerank.py):

- cross-encoder ordering;
- sigmoid score;
- missing dependency fallback;
- scoring failure fallback;
- candidate expansion;
- bounded cache;
- concurrent model loading.

### RAGFlash integration

- migration up/down;
- repository/UOW;
- Celery retry/failure;
- PostgreSQL/Qdrant state reconciliation;
- SDK filter;
- citation validator;
- preview authorization;
- SSE schema;
- E2E upload → search → citation → preview.

## Definition of Done

Chỉ coi feature hoàn thành khi:

- không còn Docling import/dependency/router/test mock;
- parser chạy bằng DeepTutor PyMuPDF4LLM implementation;
- parse cache và parser signature hoạt động;
- chunk có page/source/asset metadata;
- Qdrant payload đầy đủ;
- PostgreSQL/Qdrant failure không tạo READY giả;
- reranker dùng DeepTutor cache/fallback behavior;
- preview kiểm tra quyền, hash, page và region;
- citation không trỏ tới source đã đổi;
- frontend hiển thị citation/preview theo design system;
- unit, integration và E2E test liên quan đều pass;
- không có linter/type-check error mới;
- tài liệu/API contract được cập nhật.

## Quy trình agent phải làm ở mỗi task

1. Đọc [backend architecture](./PROJECT_ARCHITECTURE.md) và section liên quan trong
   tài liệu này.
2. Đọc implementation/test DeepTutor tương ứng.
3. Tìm call site và test hiện tại của RAGFlash.
4. Chốt contract và mapping trước khi sửa code.
5. Thực hiện bottom-up theo tier.
6. Chạy test nhỏ nhất bao phủ thay đổi.
7. Kiểm tra import, type, logging, error path và security boundary.
8. Chạy integration/E2E khi đã nối đủ các tier.
9. Báo cáo rõ file đã đổi, DeepTutor source đã port, behavior khác biệt và test.

Agent không được:

- tạo parser/reranker/preview thứ hai trùng chức năng;
- copy nguyên import path `deeptutor.*` vào backend production;
- bypass repository/UOW bằng raw DB trong service/controller;
- nuốt exception để tạo response thành công;
- dùng filesystem path do client cung cấp;
- đánh dấu READY trước khi index thành công;
- gọi tính năng là “DeepTutor implementation” nếu đó là code mới của RAGFlash.

