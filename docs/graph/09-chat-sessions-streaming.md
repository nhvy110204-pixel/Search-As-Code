# 09 — Chat Sessions, Streaming, Event Log & Compaction

> Trái tim của sản phẩm: nhận câu hỏi → chuẩn bị (mode, slash command, scope, lịch sử đã nén) → chạy agent stream SSE có resume/idempotency → ghi nhật ký sự kiện bền (session_events v2) làm nguồn sự thật để dựng lại hội thoại sau restart.
> ← INDEX: [README.md](README.md)

## 1. Việc của node này

- Node này **làm**: CRUD session/message; điều phối một lượt chat (`ChatStreamService.prepare_stream` → stream); SSE có `resume_after_event_id`, idempotency theo `client_request_id`, heartbeat + reap run chết; semantic cache; compaction lịch sử khi quá context (checkpoint vào bảng riêng); ghi/phát lại `session_events` và project ngược thành messages; fallback direct-RAG khi agent hỏng.
- Node này **không làm**: vòng lặp agent (ở [10](10-agent-runtime.md)); prompt (ở [14](14-agent-tools.md)); memory dài hạn (ở [15](15-memory.md) — node này chỉ **gọi** recall và lên lịch trích xuất sau trả lời).

## 2. File chính

**API + CRUD**

| File | Vai trò | Entry quan trọng |
|---|---|---|
| `app/api/controllers/chat.py` | `POST /stream`, `POST /interactions/{id}/answer` (ask_user/sandbox-approval callback; `plan_review` interactions are legacy — plan approval goes through `POST /chat-sessions/{id}/plan/approve` in `chat_session.py`, not the broker), `GET /commands`, `GET /chat-sessions/{id}/events`, `POST /cancel` | `stream_chat`, `cancel_chat_stream`, `list_chat_commands` |
| `app/api/controllers/chat_message.py` | CRUD message theo session | `create_chat_message`, `list_chat_messages` |
| `app/api/controllers/chat_session.py` | CRUD session | `create_chat_session`, `delete_chat_session` |
| `app/services/chat/chat_session.py` | Service CRUD session | `ChatSessionService` |
| `app/services/chat/chat_message.py` | Service CRUD message (có `serialize_chat_message`) | `ChatMessageService` |
| `app/schemas/dto/chat.py` | Hợp đồng stream: `ChatStreamRequest` (message, mode, commands, resume cursor, client_request_id...), `PreparedChatStream`, events response | `ChatStreamRequest` |
| `app/schemas/dto/chat_session.py` / `chat_message.py` | DTO CRUD | `ChatSessionResponse`, `ChatMessageResponse` |

**Điều phối stream (`ChatStreamService`)**

| File | Vai trò | Entry quan trọng |
|---|---|---|
| `app/services/chat/stream.py` | **File điều phối trung tâm** (2383 dòng): validate → resolve mode → idempotency/resume → semantic cache → preflight → chạy runner → persist outcome | `prepare_stream`, `stream_events`, `_stream_events_inner`, `cancel_owned_run` |
| `app/services/chat/stream_preflight.py` | Tiền xử lý lượt: resolve slash commands ([12](12-agent-slash-commands.md)), citation mode, meta-answer (câu hỏi về chính hội thoại) | `_resolve_turn_commands`, `run_meta_answer` |
| `app/services/chat/preparer.py` | Dựng ngữ cảnh gửi agent: lịch sử (đã compact), memory stamps, evidence cũ, system/ephemeral parts | `ChatStreamPreparer` |
| `app/services/chat/validators.py` | Giới hạn đầu vào + trần stream theo plan ([01](01-bootstrap-config.md)) | `ChatStreamValidator` |
| `app/services/chat/idempotency.py` | Chống gửi trùng theo `client_request_id` → gắn lại run đang chạy | `ChatStreamIdempotencyHandler` |
| `app/services/chat/outcome.py` | Kết lượt: ghi message/run/event terminal, cập nhật usage, phát event cuối | `ChatStreamOutcomeHandler` |
| `app/services/chat/stream_runner.py` | Cầu nối sang [10](10-agent-runtime.md): tạo runner, đăng ký rate-limit/budget cho run, flush usage định kỳ | `_create_native_runner`, `TaskBudgetExceeded` |
| `app/services/chat/stream_resume.py` | Resume: đọc journal DB, pump attachment trong process, heartbeat/stale detection | `pump_events`, `consume_db_events`, `is_stale_run` |
| `app/services/chat/stream_registry.py` | Registry attachment in-process (buffer có giới hạn) gửi lại cho client reconnect | `StreamRegistry`, `get_stream_registry` |
| `app/services/chat/stream_state.py` | Shim sang [10](10-agent-runtime.md) `runtime/stream_state.py` | — |
| `app/services/chat/streamer.py` | Lớp stream cũ cho provider chat thuần (non-agent path) qua [08](08-llm-provider-gateway.md) | `ChatStreamer` |
| `app/services/chat/providers.py` | Provider chat completion thuần (chuẩn hoá về `ChatStreamChunk`) | `ChatCompletionProvider`, `OpenAIChatCompletionProvider` |

**Lịch sử, compaction, event log v2**

| File | Vai trò | Entry quan trọng |
|---|---|---|
| `app/services/chat/compaction_window.py` | Chọn cửa sổ lịch sử cần nén khi quá ngân sách, giữ metadata tool/citation | `ContextCompactor`, `select_compaction_window` |
| `app/services/chat/compaction_recovery.py` | Nén hội thoại bằng LLM + phục hồi khi gặp context-overflow giữa chừng | `run_with_overflow_recovery`, `compact_history_entries_async` |
| `app/services/chat/context_budget.py` | Toán ngân sách token theo model ([08](08-llm-provider-gateway.md) context window) | `compaction_trigger_tokens`, `resolve_session_model_name` |
| `app/services/chat/checkpoint_store.py` | Checkpoint nén: đọc/ghi duy nhất bảng `chat_history_checkpoints` (payload legacy trong session metadata không còn được đọc; chuyển dữ liệu cũ bằng `scripts/backfill_history_checkpoints.py`) | `read_compaction_checkpoint`, `write_compaction_checkpoint` |
| `app/services/chat/session_events.py` | Ghi/đọc `session_events` (sanitize payload, settle tool-call treo, dedupe theo fingerprint) | `append_session_events`, `RealtimeSessionEvents` |
| `app/services/chat/event_loader.py` | Nạp events + archive khi mở session | `load_recent_session_events` |
| `app/services/chat/event_projection.py` | **Project events → messages** để dựng lại UI hội thoại (kể cả tool calls) | `project_messages_from_events` |
| `app/services/chat/event_projector.py` | Facade projector (loader + projection) — đường dựng lịch sử duy nhất của free-loop | — |
| `app/services/chat/session_event_lifecycle.py` | Archive lạnh/purge events cũ xuống `LocalArchiveStorage`, backfill stub | `load_archived_session_events`, `serialize_events` |
| `app/services/chat/session_event_service.py` | API service liệt kê events cho owner | `list_session_events_for_owner` |
| `app/services/chat/followup.py` | Phân loại câu hỏi nối tiếp dựa lịch sử (dùng prompt `.txt`) | `classify_followup`, `FollowupDecision` |
| `app/services/chat/scope_gate.py` | Cổng phạm vi: câu hỏi ngoài tài liệu → từ chối/đổi hướng trước khi chạy agent | `gate_for_turn`, `classify_scope`, `ScopeDecision` |
| `app/services/chat/semantic_cache.py` | Cache câu trả lời theo vector câu hỏi (Qdrant collection riêng, TTL, không cache refusal) | `SemanticCacheManager`, `should_cache_answer` |
| `app/services/chat/direct_rag_fallback.py` | Đường dự phòng: RAG thẳng (retrieval → LLM trả lời) khi agent loop lỗi, vẫn có citation | `DirectRAGFallbackService` |
| `app/services/chat/constants.py` | Hằng số node | — |
| `app/observability/stage_timing.py` (qua `app/services/chat/stage_timing.py`) | Đo thời gian từng giai đoạn của lượt chat; file ở `services/chat/` chỉ re-export | `observe_async_stage` — xem [18](18-observability-audit.md) |

**Dữ liệu**

Models: `app/models/chat_session.py` (`chat_sessions`), `app/models/chat_message.py` (`chat_messages`), `app/models/chat_stream_run.py` (`chat_stream_runs`: vòng đời run, heartbeat), `app/models/chat_stream_event.py` (`chat_stream_events`), `app/models/session_event.py` (`session_events`), `app/models/session_event_archive.py`, `app/models/session_input.py` (`session_inputs`: lượt vào/yêu cầu tương tác đang chờ), `app/models/chat_history_checkpoint.py`, `app/models/message_feedback.py`; repositories tương ứng: `app/repositories/chat_session.py`, `app/repositories/chat_message.py`, `app/repositories/chat_stream_run.py`, `app/repositories/chat_stream_event.py`, `app/repositories/session_event.py`, `app/repositories/session_event_archive.py`, `app/repositories/chat_history_checkpoint.py`; DTO: `app/schemas/dto/chat_message.py` (ngoài `dto/chat.py`, `dto/chat_session.py` ở bảng trên).

## 3. Flow một lượt chat

```
POST /chat/stream
1. validate (validators) → resolve mode TRƯỚC TIÊN (ModeRouter.resolve_requested):
   id của mode thuộc fingerprint idempotency + scope cache nên phải canonical hoá đầu tiên,
   mode lạ/disabled → bỏ qua, fail-closed về default ([11](11-agent-modes.md)).
   Ngay sau đó resolve slash commands MỘT lần (preferences + registry lọc theo picker mode)
   và tính effective mode ([11](11-agent-modes.md)) — dùng cho idempotency, scope gate,
   followup, semantic cache và run metadata bên dưới
2. idempotency: client_request_id đã có run?
   - đang chạy trong process → reattach + replay phần client thiếu (cursor sau trim → rơi xuống journal DB)
   - đang chạy ở worker khác/quá buffer → poll durable journal
   - run stale không còn ai giữ → reap (terminal event FAILED) rồi xử lý tiếp
   - terminal → replay journal nguyên văn (giữ đúng steps + lỗi cuối) / legacy replay / 409
3. preflight: áp các lệnh đã resolve ở bước 1 ([12](12-agent-slash-commands.md)) → citation/exhaustive merge;
   meta-answer nếu câu hỏi hỏi về chính hội thoại; scope gate (theo effective mode) loại câu ngoài phạm vi
4. preparer dựng ngữ cảnh: lịch sử (+ checkpoint nén nếu có), memory recall ([15](15-memory.md)), stamp
5. semantic cache trúng → trả ngay (không chạy agent); miss → stream_runner tạo AgentLoopRunner ([10](10-agent-runtime.md))
6. events phát SSE đồng thời ghi journal session_events; outcome kết lượt (message, run terminal, usage)
7. sau trả lời: lên lịch memory extraction ([15](15-memory.md)); lưu semantic cache ([21](21-background-tasks.md))
```

Compaction: khi lịch sử vượt `compaction_trigger_tokens`, `ContextCompactor` chọn cửa sổ, LLM tóm tắt bằng prompt `history_compaction_system.txt`, checkpoint ghi DB; gặp `context_overflow` từ provider giữa chừng thì `run_with_overflow_recovery` nén cưỡng bức rồi chạy lại.

## 4. Invariants / gotchas

- **Journal là nguồn sự thật**: `session_events` (DB) quyết định UI sau restart/reconnect; buffer in-process (`StreamRegistry`) chỉ là lớp đệm có giới hạn — cursor nằm sau điểm trim phải rơi xuống DB, đừng coi mất event in-process là mất dữ liệu.
- **Chống gửi trùng (idempotency)** nằm ở đầu flow và gắn với `mode` đã resolve: đổi thứ tự resolve mode sẽ vỡ cả idempotency lẫn cache.
- **Reap run stale**: run `STARTED/STREAMING` không heartbeat quá ngưỡng được coi là worker chết → ghi terminal FAILED để client replay được thay vì kẹt 409 mãi.
- **Projector là đường dựng lịch sử duy nhất của free-loop**: `stream.py` luôn nạp `history_events` cho mode chat và free-loop runner chỉ dùng `project_messages_from_events` (không còn legacy `project_tool_history`, shadow-compare hay flag `HISTORY_EVENT_PROJECTOR_*`); sửa shape event phải sửa cả projection. Luật projector khi branch không xác định được (branch rỗng/không có ids): suy chuỗi từ `parent_message_id` trong events; branch có một phần id thiếu trong events thì bỏ qua id thiếu, giữ thứ tự các id còn lại; node thiếu content (vd stub `message.assistant` ghi trước khi có text) được điền từ event cùng `message_id` có content ở sau, nếu không render content rỗng — không bao giờ làm mất toàn bộ lịch sử vì một node hỏng. Preparer vẫn tải branch rows từ `chat_messages` để xác định branch ids + ngữ cảnh grounded/compaction, nhưng free-loop không còn project từ các rows đó. Session cũ chưa có events phải chạy `scripts/backfill_session_events.py` (idempotent, có `--dry-run`) trước khi cut-over, nếu không lượt chat đầu tiên sau cut-over sẽ thấy lịch sử trống.
- Semantic cache **không** cache câu trả lời từ chối/bị scope-gate chặn (`should_cache_answer`), và cache bị xoá khi tài liệu liên quan bị xoá ([03](03-projects-documents.md)).
- **Checkpoint nén chỉ nằm ở bảng `chat_history_checkpoints`**: read/write qua `checkpoint_store` không còn chạm metadata của phiên (flag `HISTORY_CHECKPOINT_TABLE_ENABLED` đã gỡ); payload `metadata_["history_compaction"]` cũ bị bỏ qua khi đọc. Trước khi deploy bản gỡ legacy này trên DB có payload cũ, chạy `scripts/backfill_history_checkpoints.py` (idempotent, có `--dry-run`) để chuyển chúng vào bảng.
- **Plan state được đối chiếu từ journal ngay đầu prepare**: sau khi refresh session, `prepare_stream` nạp tối đa 50 `plan.*` events gần nhất và `reconcile_plan_state` ([11](11-agent-modes.md)) gộp với `metadata.plan` (journal thắng khi revision cao hơn và có content; metadata thắng khi cao hơn; cùng revision chỉ áp dụng lifecycle events cùng revision) — state adopt được ghi ngược vào metadata best-effort trong chính prepare. Khi lượt grounded đầu tiên tiêu thụ `pending_execution`, cùng transaction tạo run cũng ghi `plan.execution_started` nên crash giữa chừng không khiến plan bị thực thi hai lần từ metadata cũ.

## 5. Liên kết graph

- **Upstream**: FE qua `controllers/chat.py`; [21](21-background-tasks.md) semantic-cache/lifecycle tasks; startup reap ở [01](01-bootstrap-config.md).
- **Downstream**: [11](11-agent-modes.md) mode, [12](12-agent-slash-commands.md) commands, [10](10-agent-runtime.md) runner/bus/telemetry, [08](08-llm-provider-gateway.md), [15](15-memory.md), [07](07-retrieval-search-citations.md) (fallback + citation evidence), [19](19-data-layer.md).

## 6. Tài liệu sâu liên quan (thư mục cha `docs/`)

`compaction-and-event-log.md`, `session-events-v2.md`, `compaction-checkpoint-prod-plan.md`, `followup-history-architecture.md`, `normal-free-loop-pattern.md`

## 7. Test liên quan

`tests/test_chat_free_loop.py`, `tests/test_stream_bus.py`, `tests/test_stream_cancel.py`, `tests/test_stream_disconnect.py`, `tests/test_sse_adapter.py`, `tests/test_sse_contract_golden.py`, `tests/test_session_events.py`, `tests/test_session_events_v2.py`, `tests/test_session_event_lifecycle.py`, `tests/test_session_event_projector.py`, `tests/test_history_compaction_recovery.py`, `tests/test_history_followup.py`, `tests/test_semantic_cache.py`, `tests/test_direct_rag_fallback.py` (tìm theo tiền tố `test_chat*`/`test_stream*`/`test_session*`/`test_history*` trong [22](22-testing-eval-ops.md))
