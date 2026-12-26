# Production plan: lưu trữ checkpoint nén lịch sử chat

Ngày lập: 2026-12-25. Trạng thái: **PLAN — chưa triển khai code**.
Cập nhật 2026-12-25 (đã deploy trên DB dev): **Pha 1 + Pha 2 đã implement và
đã chạy thật** — `alembic upgrade head` lên `d5a9c2e7f401` (kèm migration
`system_configs` còn thiếu), backend restart, backfill chạy
(`scanned=0`: DB chưa có checkpoint legacy nào), bật
`HISTORY_CHECKPOINT_TABLE_ENABLED=true` bằng env của process backend và
test live trên trình duyệt đạt (meta/meta/rewrite, 0 lỗi checkpoint).
Lưu ý: env chỉ áp dụng cho process khởi động tay hiện tại — khi deploy thật
phải đặt biến này trong cấu hình triển khai. Migration B (dọn legacy) chờ
quan sát 7–14 ngày; pha 3 (Redis) chờ cổng metrics §6.
Phạm vi: cơ chế lưu/đọc checkpoint tóm tắt lịch sử trong
`app/services/chat/preparer.py` (`_llm_compacted_block`, `_read/_write_compaction_checkpoint`).
Kiến trúc tổng thể xem `docs/followup-history-architecture.md`. Plan này chỉ
quyết định **checkpoint là dữ liệu phái sinh (derived cache) thì lưu ở đâu cho
đúng production**, không thay đổi trigger, prompt nén, hay pipeline trả lời.

## 1. Hiện trạng và vấn đề cần xử lý

Checkpoint hiện lưu ở `ChatSession.metadata_["history_compaction"]` (cột JSONB
kế thừa từ `MetadataMixin`) và được đọc/ghi qua **`self.db` của request**
trong `asyncio.to_thread` (`preparer.py:497-548, 588-623`). Ba vấn đề:

1. **Thread-safety / transaction dùng chung**: SQLAlchemy `Session` không
   thread-safe. `_write_compaction_checkpoint` gọi `db.commit()` — có thể
   commit luôn các thay đổi đang dở dang của request (cùng session được
   `UnitOfWork` dùng trong `prepare_messages`); đường lỗi lại gọi
   `db.rollback()` trên cùng session request, rủi ro hủy pending changes.
2. **Phình row `chat_sessions`**: checkpoint tối đa ~8000 ký tự
   (`HISTORY_COMPACTION_MAX_CHARS`) nằm trong JSONB của entity mà mọi query
   list/load session đều kéo theo, dù API không hề hiển thị field này.
3. **Một slot duy nhất trên row dùng chung**: ghi checkpoint = ghi cả row
   phiên (WAL + lock không cần thiết), cạnh tranh với các update metadata khác.

Điểm cần **giữ nguyên** (invariant): checkpoint mất/hỏng tối đa chỉ tốn một
lần tóm tắt lại bằng LLM rồi fallback nén trích xuất — không bao giờ được làm
fail request. Dữ liệu gốc luôn là `chat_messages` trong Postgres.

## 2. Kiến trúc đích (3 pha, mỗi pha độc lập giao được)

| Pha | Nội dung | Giá trị | Rủi ro |
|---|---|---|---|
| **1. Cô lập session** | Đọc/ghi checkpoint bằng **session ngắn hạn riêng** (`SessionLocal()` mở trong thread, đóng trong `finally`), inject qua `session_factory` để test. Không đổi nơi lưu. | Hết lỗi thread-safety + commit/rollback dùng chung — quan trọng nhất, làm trước | Thấp |
| **2. Bảng riêng** | Bảng `chat_history_checkpoints` (1 dòng/session), dual-read legacy → migrate-on-read, ghi chỉ vào bảng mới, sau quan sát mới dọn legacy trong `metadata_` | Hết phình row, upsert nguyên tử, retention theo `updated_at`, xóa theo session bằng FK CASCADE | Trung bình (migration + backfill) |
| **3. Redis read-through (tùy chọn, có cổng điều kiện)** | Redis TTL 7 ngày (sliding) trước bảng; ghi DB trước rồi mới `SETEX` Redis | Chỉ bật khi đo được checkpoint-read là hot path (xem §6) | Trung bình (nhất quán 2 tầng) |

Nguyên tắc xuyên suốt: **Postgres là nguồn thật duy nhất; Redis (pha 3) chỉ là
cache phái sinh**, mất thì tự rơi xuống DB. Vì DB tập trung là lợi thế
production (nhiều replica đọc chung, backup được) so với lưu đĩa local kiểu
DeepTutor/Harness (giả định 1 máy) — plan không đi ngược hướng đó.

## 3. Pha 1 — Cô lập DB session cho checkpoint IO (PR riêng, không schema)

Thay các helper dùng `getattr(self, "db", None)` bằng store nhận
`session_factory` (mặc định `SessionLocal` từ `app/core/database.py`, theo
pattern sẵn có ở `app/tasks/*`, `app/core/trace.py`):

```python
class _CheckpointIo:
    def __init__(self, session_factory=SessionLocal): ...
    def read(self, session_id, version) -> dict | None:   # with factory() as db: ...
    def write(self, session_id, version, payload) -> None: # commit/rollback CHỈ trên session này
```

- `ChatStreamPreparer.__init__(db, checkpoint_session_factory=SessionLocal)`:
  `db` giữ nguyên cho luồng chính; checkpoint IO đi đường riêng. Vẫn giữ
  guard: factory ném lỗi → trả `None`/bỏ qua (fail-open như hiện tại).
- `_resolve_session_model_name` **không** thuộc pha này (nó đọc session trong
  luồng chính cùng thread, identity-map hit là rẻ) — chỉ ghi nhận để rà soát
  sau; không đổi trong PR này để giữ diff nhỏ.

**Acceptance**: mock assert request `db.commit/rollback` không bao giờ được
gọi từ đường checkpoint; lỗi ghi checkpoint không ảnh hưởng transaction
request; đóng session trong mọi đường (kể cả exception) — kiểm bằng fake
factory đếm open/close.

## 4. Pha 2 — Bảng `chat_history_checkpoints`

### 4.1. Schema

Model mới `app/models/chat_history_checkpoint.py`, đăng ký trong
`app/models/__init__.py` (alembic `env.py` import `app.models` + `Base.metadata`
nên autogenerate nhìn thấy). **Không** kế thừa `AIEntityMixin` (bảng derived
cache không cần soft-delete/metadata audit) — chỉ dùng `Base` + cột tường minh:

| Cột | Kiểu | Ghi chú |
|---|---|---|
| `session_id` | UUID PK, FK `chat_sessions.id` ON DELETE CASCADE | 1 checkpoint/session; khóa chính = đường đọc duy nhất |
| `summary` | Text NOT NULL | App cap 8000 ký tự; DB `CheckConstraint(char_length(summary) <= 16000)` nới lỏng hơn app |
| `covered_through_id` | UUID NOT NULL (**không FK**) | Chỉ để so khớp với danh sách message của span; message bị xóa cứng không được vỡ checkpoint |
| `covered_count` | Integer NOT NULL, `>= 0` | |
| `version` | String(32) NOT NULL | `HISTORY_COMPACTION_PROMPT_VERSION`; sai version = miss |
| `created_at`, `updated_at` | timestamptz, server_default now(), onupdate now() | `updated_at` có index phục vụ retention job |

Đọc = 1 PK lookup. Ghi = upsert nguyên tử:
`INSERT ... ON CONFLICT (session_id) DO UPDATE` (Postgres dialect) — hai
stream cùng session ghi đồng thời thì last-writer-wins, vẫn an toàn vì phía
đọc luôn kiểm `covered_through_id ∈ older_ids` trước khi dùng/fold-in (giữ
nguyên logic hiện tại ở `preparer.py:593-599`).

### 4.2. Migration (down_revision = head hiện tại `c3e9a1b4d702`)

Theo quy trình **expand → migrate → contract**:

1. **Migration A (additive)**: chỉ `create_table` + index `updated_at`.
   Chạy được độc lập, code cũ không đọc bảng này nên rollback = drop bảng.
2. **Backfill script riêng** `scripts/backfill_history_checkpoints.py`
   (idempotent, có `--dry-run`, chạy theo batch): đọc
   `chat_sessions.metadata_->'history_compaction'`, chỉ lấy dòng đủ điều kiện
   (summary không rỗng, `covered_through_id` parse được UUID — guard bằng
   regex trước khi cast, đếm số dòng bỏ qua), upsert vào bảng mới.
   Không nhét backfill vào migration A để migration giữ nhanh và khóa bảng ngắn.
3. **Migration B (contract, làm sau cùng)**: xóa key `history_compaction`
   khỏi `metadata_` của các phiên cũ (UPDATE theo batch condition
   `metadata_ ? 'history_compaction'`). Cột `metadata_` giữ nguyên dùng chung.

### 4.3. Đọc/ghi dual-phase + flag

Thêm setting (env + cân nhắc đưa vào runtime-config như các
`HISTORY_*` khác để tắt khẩn cấp không cần redeploy):

- `HISTORY_CHECKPOINT_TABLE_ENABLED` (default `False` lúc mới deploy).

Hành vi khi bật: **đọc** bảng mới → miss thì đọc legacy `metadata_` → hit
legacy thì dùng luôn + ghi lại sang bảng mới (migrate-on-read, best-effort).
**Ghi**: chỉ ghi bảng mới. Khi tắt flag: quay về đường `metadata_` cũ 100%.

Thứ tự deploy: backup/snapshot DB → chạy Migration A → deploy code với flag
`False` → chạy backfill → bật flag → quan sát 7–14 ngày (§6) → Migration B.

## 5. Pha 3 — Redis read-through (chỉ khi đạt cổng §6)

- Key: `chat_history_checkpoint:{session_id}:{version}` (namespace riêng,
  không đụng key `chat_history:session:{id}` của `RedisCacheService`), value
  JSON `{summary, covered_through_id, covered_count}`, TTL 7 ngày sliding —
  mỗi lần backfill lại reset TTL. Dùng lại pattern `redis_cache_service.redis`
  sẵn có, mọi lỗi Redis = fail-open xuống DB.
- Đọc: Redis (validate version + covered id như DB) → DB → backfill Redis.
  Ghi: **DB trước**, SETEX Redis sau.
- Flag `HISTORY_CHECKPOINT_REDIS_ENABLED` default `False`; tắt phát là về
  DB-only ngay lập tức. Chấp nhận Redis bị evict theo `maxmemory-policy` là
  miss bình thường — không đổi policy toàn cục vì checkpoint keys.
- “Mới ở Redis, cũ ở DB” do TTL tự tạo ra, không cần job chuyển dữ liệu:
  hết hạn Redis thì lần đọc sau tự nạp lại từ DB.

## 6. Quan trắc và cổng quyết định (đo trước khi tối ưu tiếp)

Thêm counters/histogram theo pattern metrics hiện có của app (Prometheus
`/metrics`):

- `chat_checkpoint_read_total{result=hit|miss|legacy|error, store=db_table|redis}`
- `chat_checkpoint_write_total{result=ok|error}`
- `chat_checkpoint_read_duration_seconds` (histogram)
- `chat_compaction_fallback_total{reason=extractive}` (theo dõi invariant
  fail-open; đã có log warning ở `_llm_compacted_block`)

Chỉ bật pha 3 khi thỏa một trong các điều kiện đo được trong ≥7 ngày:
read p95 > 25ms kéo dài, **hoặc** thời gian checkpoint IO chiếm >1% tổng thời
gian stream, **hoặc** DB chuyển sang latency cao hơn (remote/vùng khác) khiến
read p95 > 50ms. SLO: read p95 < 50ms; tỉ lệ write error < 0.1% (lỗi chỉ gây
recompute, không bao giờ 5xx cho user); tỉ lệ fallback không tăng sau deploy.

## 7. Retention và vòng đời

- Xóa cứng theo session: FK CASCADE lo phần xóa thật; session bị soft-delete
  thì job retention (Celery task theo pattern `app/tasks/`, batch 500 dòng/lần)
  xóa checkpoint của phiên đã `is_deleted` quá 30 ngày **hoặc** `updated_at`
  quá 90 ngày (giá trị khởi điểm, chốt lại khi review). Pha 2 có thể chạy
  script thủ công trước, tự động hóa sau.
- Bump `HISTORY_COMPACTION_PROMPT_VERSION` vô hiệu hóa logic mọi checkpoint
  cũ (đọc kiểm version); dòng cũ bị ghi đè ở lần nén tiếp theo hoặc dọn bởi
  retention.
- Bảo mật: summary chỉ chứa nội dung hội thoại đã có trong `chat_messages`
  cùng mức nhạy cảm — không log summary; Redis pha 3 dùng cùng hạ tầng
  Redis hiện tại (cùng VPC/TLS như cache khác).

## 8. Kế hoạch test

**Pha 1**: fake `session_factory` — assert session riêng được đóng mọi đường,
request db không bị commit/rollback; ghi lỗi vẫn trả fallback như cũ. Chuyển
`_FakeDb` trong `tests/test_history_followup.py` sang fake factory tương ứng.

**Pha 2**: unit — upsert ghi đè đúng 1 dòng/session, version mismatch = miss,
covered id ngoài span = miss (giữ test hiện có), legacy migrate-on-read;
migration — `upgrade`/`downgrade` trên DB scratch, backfill chạy 2 lần cho
kết quả như chạy 1 lần (idempotent), dòng `metadata_` hỏng không làm vỡ
backfill (đếm skip).

**Pha 3**: Redis hit/miss/down đều cho cùng kết quả như DB-only; tắt flag về
DB-only không cần redeploy.

**Hồi quy bắt buộc**: bộ suite mục tiêu đã dùng (`test_history_followup`,
`test_agent_prompts`, `test_semantic_cache`, `test_user_preferences`,
`test_sac_api_stream`, `test_capability_routing`,
`test_agent_tools_t1_t3_t2`, `test_llm_native_adapters`,
`test_memory_working_memory`) — baseline hiện tại 171 passed / 3 lỗi cũ
không liên quan.

**Live test riêng cho đường checkpoint** (hiện chưa chạm tới vì session ngắn):
tạo session dài vượt trigger bằng script/API insert nhiều message đủ token,
xác nhận: (a) có dòng trong `chat_history_checkpoints`, (b) turn sau fold-in
mà summarizer chỉ được gọi 1 lần, (c) counters tăng đúng, (d) bộ 4 câu
follow-up cũ trên trình duyệt vẫn đúng.

## 9. Rollback theo từng điểm

| Thời điểm | Cách rollback |
|---|---|
| Sau pha 1, trước migration | Revert PR; không có thay đổi schema |
| Sau Migration A, chưa bật flag | `alembic downgrade` drop bảng an toàn (chưa có dữ liệu là nguồn thật) |
| Đã bật flag ghi bảng mới | Tắt `HISTORY_CHECKPOINT_TABLE_ENABLED` về legacy. `metadata_` cũ **vẫn còn nguyên** tới tận Migration B; checkpoint legacy hơi cũ vẫn đúng cho span cũ (logic covered-id tự bảo vệ), phần fold-in mới nhất lúc rollback cùng lắm phải tính lại — không mất dữ liệu gốc |
| Sau Migration B (đã xóa legacy) | Không rollback về `metadata_` được nữa; chỉ sửa tiến (fix-forward trên bảng mới) — vì vậy Migration B chỉ làm sau ≥7 ngày metrics sạch |

## 10. Ước lượng và thứ tự thực hiện

| Bước | Việc | Ước lượng |
|---|---|---|
| PR-1 | Pha 1: session factory riêng + test | 0,5 ngày |
| PR-2 | Pha 2: model + Migration A + dual-read/write sau flag + backfill script | 1–2 ngày |
| Vận hành | Backfill, bật flag, quan sát 7–14 ngày theo §6 | theo lịch |
| PR-3 | Migration B dọn legacy (sau khi metrics sạch) | 0,5 ngày |
| PR-4 (tùy chọn) | Pha 3 Redis, chỉ khi đạt cổng §6 | ~1 ngày + quan trắc |

**Quyết định cần chốt khi review plan này**: (1) retention 90 ngày có hợp
lý không; (2) flag pha 2 đưa vào runtime-config hay chỉ env; (3) backfill
script chạy tay lúc deploy hay đưa vào cron nội bộ — đề xuất: script chạy
tay 1 lần + retention tự động bằng Celery sau.

Sau khi triển khai xong từng pha, cập nhật lại
`docs/followup-history-architecture.md` (mục Compaction v2 + Known
limitations) cho khớp hiện trạng.
