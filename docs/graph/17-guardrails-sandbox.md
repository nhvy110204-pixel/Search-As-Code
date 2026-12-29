# 17 — Guardrails & Sandbox

> Lớp an toàn: phát hiện prompt-injection và lệch phạm vi ở tầng truy vấn, che dữ liệu nhạy cảm trong log/telemetry, từ chối chủ động câu ngoài phạm vi, và thực thi code không tin cậy trong sandbox (Docker hoặc runner từ xa) có giới hạn slot, timeout và huỷ được.
> ← INDEX: [README.md](README.md)

## 1. Việc của node này

- Node này **làm**: kiểm tra đầu vào (injection/relevance), redact dữ liệu nhạy cảm trước khi ra log/trace/bên thứ ba, dựng câu từ chối có cấu trúc, validate AST + thực thi code sandbox, giới hạn đồng thời chạy sandbox.
- Node này **không làm**: cổng phạm vi mức hội thoại của chat (ở [09](09-chat-sessions-streaming.md) `scope_gate.py` — node này cho router mức truy vấn còn node 09 cho mức lượt); bản thân SDK mà code sandbox gọi (ở [16](16-sac-sdk-runner.md)).

## 2. File chính

| File | Vai trò | Entry quan trọng |
|---|---|---|
| `app/guardrails/router.py` | Kiểm tra truy vấn: phát hiện injection (mẫu + đặc trưng ngữ nghĩa), độ liên quan cosine với project, dùng embedding/gateway của [08](08-llm-provider-gateway.md) | `detect_prompt_injection`, `check_query_relevance`, `cosine_similarity` |
| `app/guardrails/redactor.py` | Che secret/PII trong text và cắt snippet nguồn an toàn cho telemetry | `redact_text`, `redact_sensitive_data`, `truncate_source_snippets` |
| `app/guardrails/alignment.py` | Dựng câu từ chối chủ động khi nội dung ngoài phạm vi (dùng ở fallback/finalizer) | `build_proactive_refusal` |
| `app/guardrails/sandbox.py` | **Sandbox executor**: validate AST, chạy trong Docker (`SANDBOX_DOCKER_IMAGE`, giới hạn CPU/memory/network) hoặc POST sang runner ([16](16-sac-sdk-runner.md)), timeout + cancel theo dõi | `SandboxExecutor`, `validate_code`, `ASTValidator`, `ExecutionResult` |
| `app/guardrails/__init__.py` | Export 4 module trên | — |
| `app/services/agent/tools/catalog/sandbox.py` | Tool `sandbox.exec` cho agent (bọc `SandboxExecutor`, timeout `TOOL_TIMEOUT_SANDBOX_S`) | `sandbox_exec_handler`, `register_sandbox_tools` |
| `app/services/agent/sandbox_slot_limiter.py` | Giới hạn slot chạy sandbox: theo user + toàn cục, TTL chống rò slot (ở [10](10-agent-runtime.md), liệt kê ở đây vì gắn chặt với sandbox) | `SandboxSlotLimiter` |

## 3. Flow

```
Đầu vào lượt/truy vấn:
  router.detect_prompt_injection + check_query_relevance (cosine với [06] vector của project)
  → nghi vấn: hạ cấp/thừa hưởng quyết định của scope_gate ([09])
Mọi đường ghi log/telemetry: redactor.redact_* trước khi rời tiến trình ([18])
Thực thi code không tin cậy (mode sac / sandbox.exec):
  slot limiter (10) → ASTValidator chặn import/mẫu nguy hiểm
  → SandboxExecutor: Docker cục bộ hoặc runner HTTP ([16] runner/server.py)
     kèm task token ([02] internal_sdk_auth) để SDK bị giới hạn ngân sách theo task
  → timeout/cancel: giết process-group; kết quả quá lớn → spill ([16])
```

## 4. Cấu hình then chốt

`SANDBOX_RUNTIME`, `SANDBOX_DOCKER_IMAGE`, `SANDBOX_CPU`, `SANDBOX_MEMORY`, `SANDBOX_DOCKER_NETWORK`, `SANDBOX_RUNNER_URL`, `SANDBOX_RUNNER_TOKEN`, `SANDBOX_RUNNER_TIMEOUT_SECONDS`, `SANDBOX_GLOBAL_CONCURRENCY_LIMIT`, `SANDBOX_USER_CONCURRENCY_LIMIT`, `INTERNAL_SDK_BASE_URL`. Image sandbox đóng gói riêng ở `docker/sandbox.Dockerfile` ([22](22-testing-eval-ops.md)).

## 5. Invariants / gotchas

- Sandbox **không bao giờ** chạy code trong tiến trình chính: execution luôn qua Docker hoặc runner tách biệt, kèm slot + token. Shortcut chạy trực tiếp là lỗ hổng bảo mật nghiêm trọng nhất có thể thêm vào hệ.
- Redactor là cổng cuối trước Langfuse/log: dữ liệu mới (token, key, PII) chỉ được phép xuất hiện sau khi qua `redact_text`; thêm trường telemetry mới phải kiểm tra đường này.
- `check_query_relevance` là tín hiệu mềm (cosine), không phải phán quyết cứng: quyết định chặn cuối cùng thuộc scope gate của [09](09-chat-sessions-streaming.md).
- Cancel sandbox phải giết cả process-group (`_kill_process_group` phía runner) và nhả slot; slot rò sẽ chặn sandbox cho user tới khi TTL hết.

## 6. Liên kết graph

- **Upstream**: [14](14-agent-tools.md) `sandbox.exec`; [13](13-agent-steps.md) executor/finalizer (alignment); [10](10-agent-runtime.md) telemetry (redactor).
- **Downstream**: [16](16-sac-sdk-runner.md) runner + SDK mà code được phép gọi; [06](06-embeddings-vectorstore.md) vector cho relevance; [08](08-llm-provider-gateway.md) gateway trong router.

## 7. Test liên quan

`tests/test_guardrails.py`, `tests/test_sandbox.py`, `tests/test_sandbox_cancel.py`, `tests/test_runner_cancel.py`
