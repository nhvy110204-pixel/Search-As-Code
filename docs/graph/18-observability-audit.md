# 18 — Observability & Audit

> Nhìn thấy hệ thống đang chạy: metrics Prometheus (HTTP + nghiệp vụ), tracing OTEL, trace/span của từng lượt agent đổ vào DB + Langfuse, audit log cho hành động nhạy cảm, và đo thời gian từng giai đoạn của lượt chat.
> ← INDEX: [README.md](README.md)

## 1. Việc của node này

- Node này **làm**: định nghĩa và ghi toàn bộ metrics, khởi tạo tracing, ghi `traces`/`spans`/`audit_logs`, đẩy SDK operations sang Langfuse, đo stage timing cho chat.
- Node này **không làm**: nghiệp vụ nào — mọi ghi đều là phụ phẩm của luồng chính và **không được làm hỏng luồng chính** khi lỗi (best-effort, trừ metrics in-process là rẻ và đồng bộ).

## 2. File chính

| File | Vai trò | Entry quan trọng |
|---|---|---|
| `app/observability/metrics.py` | Prometheus registry + ASGI middleware đo HTTP; các hàm ghi metrics nghiệp vụ (chat stream, SAC task, pipeline stage, projector shadow...) | `init_metrics`, `ASGIMetricsMiddleware`, `record_chat_stream_started`, `record_sac_sdk_call` |
| `app/observability/tracing.py` | OpenTelemetry: init exporter OTLP, tạo span theo task, truyền trace-context | `init_tracing`, `trace_task_span`, `extract_trace_context` |
| `app/observability/stage_timing.py` | Đo thời gian từng giai đoạn của lượt chat (`ChatStageTimings`) | `observe_async_stage`, `observe_chat_stage` |
| `app/services/chat/stage_timing.py` | Shim re-export từ `observability/stage_timing.py` (giữ đường import cũ của services/chat) | — |
| `app/core/langfuse_tracing.py` | Đẩy `sdk_operations` + span sang Langfuse (callback/flush async, tôn trọng `LANGFUSE_ENABLED`) | `flush_sdk_operations_to_langfuse`, `get_langfuse_callback` |
| `app/core/audit.py` | Ghi audit log đã sanitize (qua UnitOfWork + metrics) | `log_audit_event`, `sanitize_audit_context` |
| `app/core/trace.py` | Helper ghi span cô lập (lỗi ghi trace không lan ra luồng chính) | `trace_span_isolated` |
| `app/core/logger.py` | Cấu hình logging (UTF-8 stdio trên Windows) + decorator ranh giới service | `configure_utf8_stdio`, `service_boundary` |
| `app/models/audit_log.py` | Bảng `audit_logs` | `AuditLog` |
| `app/models/trace.py` | Bảng `traces` | `Trace` |
| `app/models/span.py` | Bảng `spans` | `Span` |
| `app/repositories/audit_log.py` | Repository audit | `AuditLogRepository` |

Ghi trace của agent: `TelemetryRecorder` ở [10](10-agent-runtime.md) `runtime/telemetry.py` là nơi *dùng* các bảng/metrics này.

## 3. Flow

```
Request → ASGIMetricsMiddleware (18) ghi http metrics → controller/service
Agent run (10 telemetry) → traces/spans (DB) + metrics nghiệp vụ
SDK operations (16) → langfuse_tracing flush → Langfuse (nếu bật)
Hành động nhạy cảm (auth, xoá, đội BYOK...) → audit.log_audit_event (sanitize context)
Stage timing (09 stream) → observe_* đo prepare/run/persist từng lượt
```

## 4. Cấu hình then chốt

`METRICS_ENABLED`, `METRICS_PATH`, `PROMETHEUS_MULTIPROC_DIR`, `TRACING_ENABLED`, `OTEL_EXPORTER_OTLP_ENDPOINT`, `OTEL_SERVICE_NAME`, hàng loạt `TRACING_BATCH_*`, `LANGFUSE_ENABLED/HOST/PUBLIC_KEY/SECRET_KEY`, `TRACE_SOURCE_SNIPPET_MAX_CHARS` (giới hạn snippet nguồn đưa vào trace — qua redactor của [17](17-guardrails-sandbox.md)).

## 5. Invariants / gotchas

- Mọi ghi observability từ luồng async phải qua `run_db_task` ([10](10-agent-runtime.md)) hoặc helper cô lập (`trace_span_isolated`): session đồng bộ trong event loop là lỗi hiệu năng/khoá thường gặp nhất.
- Path trong metrics được làm sạch (`_sanitize_coarse_path`): Prometheus label không được chứa ID thô — khi thêm endpoint mới, kiểm tra path template đã sạch chưa.
- Langfuse có thể tắt hoàn toàn bằng env; tắt thì flush là no-op, không ảnh hưởng nghiệp vụ.
- Snippet nguồn vào trace luôn qua redactor + cắt độ dài: tuyệt đối không đưa token/secret vào span attribute.

## 6. Liên kết graph

- **Upstream**: mọi node (đặc biệt [10](10-agent-runtime.md) telemetry, [09](09-chat-sessions-streaming.md) stage timing, [04](04-ingestion.md) pipeline metrics).
- **Downstream**: [19](19-data-layer.md) models `traces`/`spans`/`audit_logs`; [17](17-guardrails-sandbox.md) redactor; hạ tầng scrape ở [22](22-testing-eval-ops.md) (`docker/` prometheus/grafana).

## 7. Test liên quan

`tests/test_audit.py`, `tests/test_langfuse.py`, `tests/test_telemetry_recorder.py`
