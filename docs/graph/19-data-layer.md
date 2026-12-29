# 19 — Data Layer (Models, Repositories, UnitOfWork, Enums, Migrations)

> Tầng dữ liệu dùng chung: model nền (UUID + timestamp + soft-delete + audit mixins), repository nền CRUD, UnitOfWork gom mọi repo trong một transaction, enums dùng khắp hệ, và migrations Alembic — các domain models/repositories cụ thể nằm ở node sở hữu domain.
> ← INDEX: [README.md](README.md)

## 1. Việc của node này

- Node này **làm**: cung cấp nền mà mọi model/repo khác kế thừa, một transaction boundary duy nhất cho service (`UnitOfWork`), enum chuẩn cho trạng thái/loại dùng xuyên node.
- Node này **không làm**: chứa model nghiệp vụ cụ thể (chúng nằm rải theo node domain — ví dụ `documents` ở [03](03-projects-documents.md)); sửa model của domain phải đọc node đó trước.

## 2. File chính

| File | Vai trò | Entry quan trọng |
|---|---|---|
| `app/models/base.py` | Lớp nền SQLAlchemy + mixins: khoá UUID, timestamps, soft-delete, metadata JSON, audit/AI-entity | `Base`, `UUIDMixin`, `TimestampMixin`, `SoftDeleteMixin`, `MetadataMixin`, `AuditLogMixin`, `AIEntityMixin` |
| `app/models/__init__.py` | Đăng ký toàn bộ model (Alembic autogenerate cần) | — |
| `app/__init__.py` | Package gốc của ứng dụng (gần như rỗng sau khi dọn docstring) | — |
| `app/repositories/base.py` | CRUD nền: get/list theo điều kiện, soft-delete, phân trang cho mọi repo con kế thừa | `BaseRepository` |
| `app/core/unit_of_work.py` | **Transaction boundary duy nhất**: giữ session + gắn sẵn mọi repository của hệ, `commit`/`rollback`, dùng dạng context manager | `UnitOfWork` |
| `app/shared/enums.py` | Enum dùng khắp hệ: `UserPlan`, `MessageRole/Status`, `ChatStreamStatus`, `DocumentStatus`, `IngestionTaskStatus`, `StepStatus`, `TaskStatus`, `FailureType`, `ProjectStatus`, `InputSourceType/Status`, `MemoryType/Layer/Operation/Surface`, `StopReason`, `CitationValidationStatus` | (toàn bộ file) |
| `migrations/` | Alembic: `alembic.ini` ở gốc backend, 28 migration trong `migrations/versions/` | `alembic upgrade head` |

Mẫu một domain: model ở `app/models/<x>.py`, repository `app/repositories/<x>.py` kế thừa `BaseRepository`, DTO ở `app/schemas/dto/<x>.py` — xem bảng file trong từng node domain ([03](03-projects-documents.md), [09](09-chat-sessions-streaming.md), ...). Bảng tra cứu toàn hệ (bảng → model → khóa ngoại → node sở hữu, kèm danh sách migrations): [`reference-tables.md`](reference-tables.md) — sinh tự động, đừng sửa tay.

## 3. Flow một thao tác ghi

```
Controller → tạo Session + UnitOfWork(session) → service gọi uow.<repo>.<method>
→ repo dùng BaseRepository + session của UoW → uow.commit() một lần ở cuối service
Code async: KHÔNG tự cầm session — qua run_db_task ([10] runtime/db.py) với uow_factory tương ứng
```

## 4. Quy ước

- Model mới: kế thừa `Base` + mixin cần thiết, khai báo `__tablename__`, thêm vào `app/models/__init__.py`, thêm repo con + thuộc tính vào `UnitOfWork`, DTO trong `schemas/dto/`, rồi **tạo migration** (`alembic revision --autogenerate`) và kiểm tra diff migration.
- Trường JSON linh hoạt (preferences, metadata) nằm trong `MetadataMixin`/cột JSON — đổi shape phải kiểm tra nơi đọc (thường là service validate ở [02](02-auth-users-settings.md)).
- Enum mới: thêm vào `shared/enums.py`; giá trị lưu DB dạng chuỗi — đổi tên giá trị cũ là phá dữ liệu cũ, chỉ thêm mới.

## 5. Invariants / gotchas

- **Một UoW = một transaction**: cấm commit rải rác trong repo; service quyết định điểm commit. Hai UoW khác nhau trên cùng entity là nguồn lỗi nhất quán thường gặp.
- Autogenerate migration bỏ sót thay đổi trong `server_default`/JSON nên diff phải đọc tay trước khi áp.
- Soft-delete: query mặc định qua repo nền đã lọc bản đã xoá mềm — truy vấn SQL thô tự viết có thể "nhìn thấy" tài liệu đã xoá.
- `app/models/__init__.py` thiếu một model = Alembic không tạo bảng cho nó dù code chạy được trong test dùng `create_all` cục bộ.

## 6. Liên kết graph

- **Upstream**: mọi service/controller qua `UnitOfWork`; [10](10-agent-runtime.md) `run_db_task`.
- **Downstream**: PostgreSQL (qua SQLAlchemy); các node domain sở hữu model/repo cụ thể (xem [README.md](README.md#bản-đồ-node)).

## 7. Test liên quan

`tests/test_async_db_hot_path.py` (đường DB nóng), `tests/test_project_service_delete.py`, `tests/test_project_files_caching.py` — và migration được kiểm tra thủ công bằng `alembic upgrade head` trên DB rỗng.
