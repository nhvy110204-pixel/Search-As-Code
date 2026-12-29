# 15 — Memory (L1 / L2 / L3)

> Trí nhớ dài hạn của hệ: sự kiện thô (memory_events), tri thức đã lọc theo lớp — L1 cửa sổ gần đây, L2 theo project, L3 toàn cục — kèm vector Qdrant để recall ngữ nghĩa, consolidation định kỳ bằng LLM, và API cho người dùng xem/sửa/xoá trí nhớ của mình. Tắt/mở bằng `MEMORY_RECALL_ENABLED` / `MEMORY_CONSOLIDATION_ENABLED`.
> ← INDEX: [README.md](README.md)

## 1. Việc của node này

- Node này **làm**: ghi sự kiện/stamp, lưu tri thức kèm embedding + chống trùng (hash/cosine), recall có ngân sách token theo lớp, consolidation (LLM biến sự kiện thô thành ops upsert/delete có kiểm chứng ownership), xoá/đồng bộ vector, API CRUD cho user.
- Node này **không làm**: lịch sử hội thoại ngắn hạn để dựng ngữ cảnh (ở [09](09-chat-sessions-streaming.md) — memory chỉ *bơm thêm* ngữ cảnh đã recall); preferences của user (ở [02](02-auth-users-settings.md) — dù hay bị nhầm với nhau).

## 2. File chính

| File | Vai trò | Entry quan trọng |
|---|---|---|
| `app/services/agent/memory_service.py` | **Lõi**: lưu (hash + cosine dedup), recall theo ứng viên vector/DB với ngân sách L2/L3, update/delete + đồng bộ Qdrant | `MemoryService.save_memory`, `recall_candidates`, `recall_context`, `update_memory` |
| `app/services/agent/memory_consolidator.py` | Consolidation: đọc events → LLM sinh ops (prompt `memory_consolidator_system`) → validate ownership → áp dụng + resync vector | `MemoryConsolidatorService`, `parse_ops`, `validate_ops` |
| `app/services/agent/memory_stamps.py` | Ghi "stamp" sự kiện nhẹ (memory_event) không chặn luồng chính — dùng bởi preparer/ingestion/settings | `record_stamp_async`, `insert_stamp` |
| `app/services/agent/steps/memory_extractor.py` | Step cuối pipeline grounded: trích tri thức từ lượt vừa xong, chạy consolidation inline hoặc enqueue task | `memory_extractor_node` |
| `app/services/agent/tools/catalog/memory.py` | Tool `memory.recall_context` cho agent + nạp explicit preferences | `make_memory_tool`, `register_memory_tools` |
| `app/api/controllers/memory.py` | API user: `GET ''` danh sách, `PATCH /{id}`, `DELETE /{id}` (có audit) | `list_memories`, `update_memory`, `delete_memory` |
| `app/models/user_memory.py` | Bảng `user_memories` (layer, type, content, is_active...) | `UserMemory` |
| `app/models/memory_event.py` | Bảng `memory_events` (nhật ký thô: stamp/consolidation...) | `MemoryEvent` |
| `app/repositories/user_memory.py` | Repository memories | `UserMemoryRepository` |
| `app/repositories/memory_event.py` | Repository events | `MemoryEventRepository` |
| `app/schemas/dto/memory.py` | DTO memory + consolidation ops + recall context | `MemoryConsolidationOpDTO`, `MemoryRecallContextDTO` |

Chạy nền: [21](21-background-tasks.md) `app/tasks/memory_tasks.py` — `consolidate_user_memory_task`, `resync_memory_vector_task`, `purge_memory_events_task`.

## 3. Flow

```
Ghi:   stamp (stamps.py) → memory_events  |  tool memory.remember / extractor (steps)
       → save_memory: hash chống trùng → cosine dedup → insert DB → upsert vector Qdrant (collection memories)
Recall: planner/tool/preparer → recall_candidates (vector + lọc layer/project/owner)
       → recall_context: L1 = events trong MEMORY_L1_WINDOW_DAYS ngày; L2/L3 rải theo ngân sách
         MEMORY_L2_MAX_TOKENS / MEMORY_L3_MAX_TOKENS → bơm vào ngữ cảnh
Consolidate: theo lịch/task hoặc inline sau lượt → LLM (08) đọc events → ops upsert/delete
       → validate_ops kiểm ownership từng target → áp dụng → task resync xoá/sửa vector
API:   user xem/sửa/xoá trực tiếp (đi qua cùng service để vector nhất quán)
```

## 4. Dữ liệu & phân lớp

- `MemoryLayer` ([19](19-data-layer.md)): `L2_PROJECT` (gắn project) và `L3_GLOBAL`; L1 là cửa sổ thời gian trên events/lớp gần, không phải bảng riêng.
- `_coerce_layer` trong service: memory có `project_id` ép về L2, không có → L3 — đừng lưu lẫn lớp rồi mong recall đúng.
- Vector ở Qdrant collection memories với payload chứa `user_id`/`project_id`/layer: **lọc owner diễn ra trước ngân sách token**.

## 5. Invariants / gotchas

- **Ownership là bất biến khi consolidation áp ops**: ops nhắm vào memory của user khác bị `validate_ops`/`_require_target` loại — đây cũng là hàng rào bảo mật, đừng nới lỏng để "cho tiện".
- Mọi đường sửa/xoá (API, consolidation, tool) phải đi qua `MemoryService` để vector Qdrant đồng bộ; sửa DB trực tiếp sẽ sinh vector mồ côi.
- Tắt recall bằng `MEMORY_RECALL_ENABLED` phải tắt ở cả planner ([13](13-agent-steps.md)) lẫn tool `memory.recall_context` — kiểm tra cả hai nơi khi điều tra "vì sao agent không nhớ".
- Purge events có giữ lại theo `MEMORY_EVENT_RETENTION_DAYS` bằng task nền ([21](21-background-tasks.md)) — xoá tay events sẽ mất nguồn của lần consolidation sau.

## 6. Liên kết graph

- **Upstream**: [09](09-chat-sessions-streaming.md) preparer + lên lịch sau trả lời; [13](13-agent-steps.md) `memory_extractor_node` (file nằm ở node này); [14](14-agent-tools.md) tools; API user ở [02](02-auth-users-settings.md) (auth).
- **Downstream**: [06](06-embeddings-vectorstore.md) Qdrant memories; [08](08-llm-provider-gateway.md) embedding + LLM consolidation; [21](21-background-tasks.md) tasks; [19](19-data-layer.md).

## 7. Test liên quan

`tests/test_memory.py`, `tests/test_memory_api.py`, `tests/test_memory_l1_recall.py`, `tests/test_memory_working_memory.py`, `tests/test_memory_consolidator.py`, `tests/test_agent_tools_skills_memory_todo.py`
