# 16 — Search-as-Code SDK, Runner & Internal SDK API

> Mặt "lập trình được" của hệ: code do agent/user viết (trong sandbox) gọi SDK để retrieve/fanout/embed/read-spill — có hai bản: SDK trong tiến trình (imports trực tiếp) và SDK qua RPC tới runner server tách biệt; phía server có internal API với task-token giới hạn ngân sách theo task (SAC task).
> ← INDEX: [README.md](README.md)

## 1. Việc của node này

- Node này **làm**: cung cấp API SDK ổn định cho code sandbox/agent (`sdk.retrieve`, `sdk.fanout`, `sdk.llm...`), ghi `sdk_operation` cho mọi lần gọi, quản lý SAC task + ngân sách theo task, và chạy tiến trình thực thi tách biệt (`runner/server.py`: nhận exec/cancel qua HTTP có token, quản lý process-group).
- Node này **không làm**: thuật toán retrieval (ở [07](07-retrieval-search-citations.md) — SDK chỉ gói nó); việc thực thi sandbox an toàn (ở [17](17-guardrails-sandbox.md) `SandboxExecutor` gọi sang runner này).

## 2. File chính

**SDK trong tiến trình (`app/sdk/`)**

| File | Vai trò | Entry quan trọng |
|---|---|---|
| `app/sdk/__init__.py` | Facade công khai của SDK in-process | `SDK`, `SearchSDK`, `LLMSDK` (theo các submodule) |
| `app/sdk/high_level/search.py` | API tìm kiếm mức cao cho code người dùng/agent | `SearchSDK` |
| `app/sdk/high_level/llm.py` | API gọi LLM mức cao qua gateway ([08](08-llm-provider-gateway.md)) | `LLMSDK` |
| `app/sdk/low_level/retrieval.py` | Điều phối retrieve/fanout/outline | `retrieve`, `fanout`, `document_outline` — chi tiết nằm ở [07](07-retrieval-search-citations.md) |
| `app/sdk/low_level/processing.py` | Xử lý cục bộ: `rank`, `dedupe`, `embed` trong sandbox | `rank`, `dedupe`, `embed` |
| `app/sdk/low_level/spill.py` | Thư mục spill theo run: tạo locator, đọc theo lát, kiểm đường dẫn | `new_locator`, `read_spill_slice`, `validate_locator` |
| `app/sdk/low_level/transform.py` | Biến đổi trong sandbox: `cluster`, `chunk`, `parse_field` | `cluster`, `chunk` |
| `app/sdk/runner_client_sdk.py` | **SDK qua RPC**: cùng bề mặt gọi, nhưng chuyển hướng tới runner ([17](17-guardrails-sandbox.md) dùng bản này khi chạy ngoài tiến trình — xem runner/server.py) | `SDK.retrieve`, `SDK.fanout`, `SDK.embed`, `SDK.read_spill` |
| `app/sdk/types.py` | Kiểu dùng chung SDK: filters, hits, fanout outcome | `SearchHit`, `FanoutOutcome`, `RetrievalFilters` |
| `app/sdk/utils.py` | Tiện ích: dedupe hits, flatten, summarise, vendor advisory | `dedupe_hits_by_id`, `build_fanout_outcome` |

**Internal API + task**

| File | Vai trò | Entry quan trọng |
|---|---|---|
| `app/api/controllers/internal_sdk.py` | API nội bộ cho sandbox/runner: retrieve, fanout, summaries, outline, embed, đọc spill; tính tiền embedding/LLM theo task | `retrieve`, `fanout`, `embed`, `read_spill` |
| `app/core/internal_sdk_auth.py` | Task token: cấp context theo SAC task (user, project, trần token/cost) — [02](02-auth-users-settings.md) | `issue_sdk_task_token`, `get_sdk_task_context`, `SDKTaskContext` |
| `app/models/sac_task.py` | Bảng `sac_tasks` | `SACTask` |
| `app/models/sdk_operation.py` | Bảng `sdk_operations` (mọi thao tác SDK) | `SDKOperation` |
| `app/repositories/sac_task.py` | Repository SAC task | `SACTaskRepository` |
| `app/repositories/sdk_operation.py` | Repository SDK operation | `SDKOperationRepository` |
| `app/schemas/dto/sac.py` | DTO SAC task/operation/artifact | `SACTaskResponseDTO`, `SDKOperationResponseDTO` |

**Runner**

| File | Vai trò | Entry quan trọng |
|---|---|---|
| `runner/server.py` | Server thực thi tách biệt: `POST /exec`, `POST /cancel/{task_id}`, `GET /health`; xác thực bằng runner token, giết cả process-group khi cancel/hết hạn | `execute`, `cancel_execution`, `_require_runner_token` |

## 3. Flow

```
Agent viết code (13 executor / 14 sandbox tool)
→ SandboxExecutor (17) chạy code:
   ├─ trong tiến trình: import app.sdk → retrieve/fanout (facade ở 07) → ghi sdk_operation
   └─ qua runner: runner_client_sdk RPC → internal_sdk API (kèm task token 02)
       → retrieve/fanout/embed qua lõi (07/06/08) → ghi operation + tính tiền theo SAC task
→ kết quả lớn → spill xuống đĩa (locator) → tool spill.read (14) đọc theo lát
runner/server.py thực thi code người dùng trong tiến trình riêng, hủy theo process-group
```

## 4. Hợp đồng & ngân sách

- Mọi thao tác qua internal API đều gắn một SAC task: `SDKTaskContext` mang trần `MAX_TOKENS_PER_TASK`/`MAX_COST_USD_PER_TASK`; vượt trần → bị chặn ở tầng internal API + ghi nhận ở budget ([10](10-agent-runtime.md)).
- `sdk_operations` là nguồn telemetry/billing: mỗi lần retrieve/fanout/embed đều có bản ghi kèm thời lượng/kết quả (đổ sang Langfuse ở [18](18-observability-audit.md), tính tiền ở [10](10-agent-runtime.md)).

## 5. Invariants / gotchas

- Hai bản SDK phải giữ cùng bề mặt: thêm hàm mới phải thêm vào cả in-process (`app/sdk/low_level/*`/`high_level/*`) **và** `runner_client_sdk.py` + internal API, nếu không code chạy sandbox sẽ lỗi tuỳ môi trường.
- Runner là tiến trình **không tin cậy**: chỉ nhận việc qua token hợp lệ, thực thi của người dùng nằm hoàn toàn phía sau [17](17-guardrails-sandbox.md). Đừng import `runner/server.py` vào tiến trình chính.
- Spill locator là đường dẫn trên đĩa: `validate_locator`/`resolve_spill_path` chặn `../` — đây là ranh giới bảo mật đọc file, không nới lỏng.
- Đổi shape `SearchHit`/`FanoutOutcome` (`sdk/types.py`) sẽ vỡ code sandbox đã lưu của người dùng — coi như API công khai.

## 6. Liên kết graph

- **Upstream**: [17](17-guardrails-sandbox.md) executor; [13](13-agent-steps.md)/[14](14-agent-tools.md) retrieval tools.
- **Downstream**: [07](07-retrieval-search-citations.md) lõi retrieval; [06](06-embeddings-vectorstore.md); [08](08-llm-provider-gateway.md) (high-level llm + embed); [02](02-auth-users-settings.md) task token; [10](10-agent-runtime.md) budget/telemetry.

## 7. Test liên quan

`tests/test_sac_api_stream.py`, `tests/test_internal_sdk_retrieval.py`, `tests/test_fanout_batch.py`, `tests/test_fanout_semantics.py`, `tests/test_fanout_evidence_semantics.py`, `tests/test_runner_cancel.py`, `tests/test_sandbox_cancel.py`, `tests/test_sdk.py`
