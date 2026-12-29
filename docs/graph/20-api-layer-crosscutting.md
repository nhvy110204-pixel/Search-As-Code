# 20 — API Layer & Cross-cutting Utilities

> Quy ước tầng API dùng cho mọi controller + các tiện ích lõi dùng chung (Redis cache/queue, retry, nén, validate file, đếm token/giá, phát hiện ngôn ngữ, trích xuất text) — những thứ không thuộc một domain riêng nên nằm tại đây.
> ← INDEX: [README.md](README.md)

## 1. Việc của node này

- Node này **làm**: đặt khuôn mẫu controller/service/repository/DTO mà mọi domain tuân theo, và chứa các utility không gắn domain.
- Node này **không làm**: định nghĩa endpoint nghiệp vụ cụ thể (chúng ở node domain); khuôn mẫu ở đây thay đổi là thay đổi toàn hệ — đọc kỹ trước khi sửa.

## 2. File chính

**Khuôn mẫu lớp**

| File | Vai trò |
|---|---|
| `app/services/core/base.py` | `BaseService` — nền cho service (gắn logger, uow_factory...). Service domain kế thừa lớp này |
| `app/services/core/redis_service.py` | `RedisCacheService` (cache dùng chung + pub/sub cho ingestion events của [04](04-ingestion.md)) và `CachedChatMessage` |
| `app/schemas/dto/__init__.py` | Namespace DTO (DTO cụ thể nằm theo domain, xem từng node) |

**Tiện ích lõi (`app/core/`)**

| File | Vai trò | Entry quan trọng |
|---|---|---|
| `app/core/exceptions.py` | Hệ exception nghiệp vụ: lỗi provider (rate-limit/timeout/connection/auth/invalid-input), `ReconciliationError`, `QuarantineException` | `RAGFlashException`, `ProviderError` |
| `app/core/retry.py` | Retry với backoff cho thao tác hạ tầng ngoài LLM | `retry_with_backoff` |
| `app/core/validators.py` | Validate file tải lên: kích thước, loại, magic bytes DOCX, loại từ nội dung | `validate_file_size`, `validate_file_type`, `detect_file_type_from_bytes` |
| `app/core/compression.py` | Nén/giải nén dữ liệu lớn lưu DB/redis (parse payload, events) | `compress_data`, `decompress_data` |
| `app/core/utils.py` | Đếm token (tiktoken) + ước lượng chi phí embedding/chat | `count_tokens`, `get_embedding_cost`, `get_chat_cost` |
| `app/core/constants.py` | Hằng số dùng chung còn lại | — |

**Tiện ích dùng chung (`app/shared/`)**

| File | Vai trò | Entry quan trọng |
|---|---|---|
| `app/shared/language.py` | Phát hiện ngôn ngữ trả lời + câu chỉ thị ngôn ngữ cho prompt | `detect_response_language`, `response_language_instruction` |
| `app/shared/text_content.py` | Trích xuất text từ content nhiều dạng + làm sạch nội dung hiển thị cho user | `extract_text_content`, `sanitize_user_facing_content` |
| `app/shared/enums.py` | Thuộc [19](19-data-layer.md) | — |

## 3. Khuôn mẫu một API mới (theo đúng các module hiện có)

```
1. DTO      schemas/dto/<x>.py            (pydantic, validate tại biên)
2. Model    models/<x>.py                 (kế thừa base của [19], thêm vào models/__init__.py)
3. Repo     repositories/<x>.py           (kế thừa BaseRepository)
4. Service  services/<domain>/<x>.py      (kế thừa BaseService, nhận uow_factory)
5. Controller api/controllers/<x>.py      (mỏng: auth → gọi service → trả DTO)
6. Mount    api/routes/routers.py         (include_router — quên bước này là route không tồn tại)
7. Migration migrations/versions/ mới
```

Controller mẫu để bắt chước (nhỏ, chuẩn): `app/api/controllers/settings.py`, `app/api/controllers/usage.py` ([02](02-auth-users-settings.md)); service mẫu: `app/services/chat/chat_session.py` ([09](09-chat-sessions-streaming.md)). Danh sách toàn bộ route (method + path đầy đủ + handler + node): [`reference-routes.md`](reference-routes.md) — sinh tự động, đừng sửa tay.

## 4. Quy ước

- Controller chỉ làm: xác thực (`get_current_user` của [02](02-auth-users-settings.md)), lấy tham số, gọi service, map lỗi → HTTP. Không chứa logic nghiệp vụ, không chạm repository trực tiếp trong luồng chính (theo khuôn mẫu hiện hành: service giữ repo qua UoW).
- Mọi request/response qua DTO pydantic; response model khai báo rõ trên decorator route.
- Lỗi nghiệp vụ ném exception từ `core/exceptions.py` (hoặc `LLMError` của [08](08-llm-provider-gateway.md)) rồi map ở controller — tránh trả dict lỗi tuỳ tiện.
- Code async chạm hạ tầng đồng bộ (Redis sync client, DB) phải qua `run_db_task` ([10](10-agent-runtime.md)) hoặc thread riêng có chủ đích.

## 5. Invariants / gotchas

- `RedisCacheService` dùng chung cho cả cache lẫn pub/sub ingestion: đổi tên key/channel ở đây ảnh hưởng [04](04-ingestion.md) events và cache của [09](09-chat-sessions-streaming.md)/[15](15-memory.md).
- `count_tokens` dùng tiktoken theo model: model lạ không có trong bảng có thể đếm sai — đường ngân sách token ([09](09-chat-sessions-streaming.md) context_budget) nhạy cảm với sai số này.
- Validate file phải qua `core/validators.py` (cả kích thước lẫn magic bytes), không tin đuôi file/extension do client gửi.

## 6. Liên kết graph

- **Upstream**: mọi controller/service.
- **Downstream**: [19](19-data-layer.md) nền dữ liệu; [01](01-bootstrap-config.md) settings cho Redis/validator.

## 7. Test liên quan

`tests/test_redis_caching.py`, `tests/test_redis_rate_limiter.py`, `tests/test_retry_backoff.py`, `tests/test_runtime_flag.py`, `tests/test_response_language.py`
