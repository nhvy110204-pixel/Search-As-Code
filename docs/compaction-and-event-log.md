# Ba tầng nén và đóng băng: compaction chủ động, phục hồi overflow, đông lạnh + event log

Ngày lập: 2026-12-27. Trạng thái: **tài liệu mô tả cơ chế hiện tại trong code**
(đối chiếu `app/services/chat/{preparer,compaction_recovery,session_events,event_projector,outcome}.py`,
`app/services/agent/runtime/loop.py`, `app/tasks/session_event_tasks.py`).
Tài liệu này gom ba cơ chế hay bị gọi chung là “nén” nhưng bản chất khác nhau:

| Cơ chế | Kích hoạt | Nén cái gì | Lưu ở đâu | Mục đích |
|---|---|---|---|---|
| **A. Compaction chủ động** (trigger + `/compact`) | Tự động khi vượt ngân sách, hoặc người dùng gõ `/compact` | Lịch sử hội thoại cũ trong lượt hiện tại | Checkpoint DB (`chat_history_checkpoints`) + sự kiện `history.checkpoint` trong event log | Giữ lượt chat tiếp tục được khi hội thoại dài |
| **B. Phục hồi overflow** (bị động) | Provider trả lỗi tràn ngữ cảnh giữa lượt | Lịch sử trong bộ nhớ của lượt đó, rồi gọi lại đúng một lần | Chỉ trong bộ nhớ của lượt + event `history.checkpoint` tại settle | Cứu một lượt lẽ ra đã lỗi |
| **C. Đông lạnh/archive** | Phiên idle quá ngưỡng (mặc định 90 ngày) | Payload nặng của event log | File `.jsonl.gz` có sha256 + bảng mục lục `session_event_archives` | Giảm tải kho nóng, giữ khả năng khôi phục |

Memory (L1/L2/L3, working memory, spill) là một tầng riêng được mô tả ở
`docs/followup-history-architecture.md` và `docs/normal-free-loop-pattern.md` §6,
không thuộc tài liệu này.

## A. Compaction chủ động

Điểm vào duy nhất phía chuẩn bị lượt là `ChatStreamPreparer`
(`build_conversation_context` đồng bộ và bản async dùng cho stream).

1. **Ngân sách lịch sử theo cửa sổ model.** `_compaction_trigger_tokens` tính:
   `min(max(256, window * HISTORY_BUDGET_RATIO=0.35), HISTORY_PLAN_MAX_TOKENS=14000)`
   rồi chặn ở trần cũ `HISTORY_SUMMARY_TRIGGER_TOKENS=12000`; cửa sổ suy từ
   model của phiên (BYOK key → `default_model`, thiếu thì model cấu hình),
   dùng bảng cửa sổ đã port ở `app/core/llm/context_window.py`. Dưới trigger,
   lịch sử giữ nguyên văn trong ngân sách ký tự; vượt trigger thì vào nhánh nén.
2. **Cửa sổ giữ nguyên văn.** `_select_compaction_window` tách lịch sử thành
   phần cũ (sẽ nén) và phần mới giữ nguyên văn, với bảo đảm cặp
   user+assistant mới nhất luôn nguyên văn kể cả khi tự nó vượt ngân sách.
3. **Khối nén.** `_llm_compacted_block` gọi LLM tóm tắt structured checkpoint
   (prompt `history_compaction_system.txt`: giữ nguyên yêu cầu gốc, số liệu và
   marker trích dẫn nguyên văn, quyết định/ràng buộc, việc đang chờ, trạng thái
   hiện tại). Mọi lỗi (provider/timeout/parse/rỗng) đều trả `None` để caller rơi
   về khối trích xuất xác định (đầu dùng chung: giữ đuôi mới nhất, cắt đầu cũ nhất,
   giữ citation metadata đã validate).
4. **Lưu checkpoint + fold-in.** Checkpoint được persist ở bảng
   `chat_history_checkpoints` (một dòng/phiên, session riêng không đụng
   transaction của request; legacy còn đọc được từ `metadata_` khi cờ bảng tắt).
   Lần nén sau chỉ tóm tắt phần mới chưa được phủ (`covered_through_id`) gộp vào
   checkpoint trước đó; phần đã phủ thì tái dùng không gọi lại LLM.
5. **`/compact` chủ động.** Lệnh `compact` đã là lệnh thật (available, áp cho
   Tài liệu/Thường/Plan, không gắn citation mode). Gửi kèm lượt nào thì lượt đó
   ép nén ngay bất kể trigger; lịch sử quá ngắn để nén được thì vẫn trả lời bình
   thường và chỉ log `nothing_to_compact` ở mức info/debug. Mỗi lần nén thật đều
   phát một sự kiện `history.checkpoint` với `reason="manual_compact"` (trigger
   tự động là `reason="trigger"`; payload cũ thiếu reason được suy là trigger).

## B. Phục hồi overflow (bị động)

Xảy ra khi ước lượng token của mình thấp hơn thực tế của provider và lượt bị
provider từ chối vì quá dài — kể cả khi chưa vượt trigger của mình.

- Phân loại thuần `is_context_overflow_error` ở `app/core/llm/retry.py`: yêu cầu
  đồng thời mã `INVALID_REQUEST`/413 và cụm thông điệp đặc trưng theo provider
  (OpenAI “maximum context length”, Anthropic “prompt is too long”, Google
  “input token count exceeds…”), duyệt cả chuỗi nguyên nhân.
- Điểm nối duy nhất là `AgentLoopRunner._run_scoped` bọc dispatch bằng
  `run_with_overflow_recovery` (`app/services/chat/compaction_recovery.py`),
  bao quát free loop của Thường và planner/reasoner của luồng grounded.
- Khi gặp overflow và cờ `HISTORY_COMPACTION_OVERFLOW_RECOVERY_ENABLED` bật:
  chụp trạng thái đầu lượt, ép nén lịch sử trong bộ nhớ (giữ cặp mới nhất
  nguyên văn như cửa sổ chủ động, ưu tiên LLM summarizer tiêm từ tầng chat,
  lỗi thì rơi về trích xuất), khôi phục trạng thái với lịch sử đã nén và gọi
  lại **đúng một lần**. Lần hai vẫn overflow hoặc khối nén không nhỏ hơn phần
  đã thay → trả lỗi gốc, không lặp, không nuốt lỗi. Lượt bình thường không tốn
  thêm gì vì rebuild chỉ chạy sau overflow thật.
- Các nhánh reasoner/finalizer và search/synthesis loop re-raise overflow đã
  phân loại để wrapper recovery nhận được. Nếu FREE_LOOP đã stream text trước
  overflow, loop phát `message.reset` trước khi retry để UI không giữ câu trả
  lời cụt. Lời gọi phụ ngoài dispatch lượt chính vẫn không được tự động retry;
  recovery nén trên entries trong bộ nhớ nên không ghi bảng checkpoint DB
  (checkpoint được ghi trong event log khi settle).

## C. Đông lạnh / archive (lưu trữ, không phải nén ngữ nghĩa)

Đông lạnh không thay đổi những gì model thấy ở lượt sau trong phiên đang hoạt
động; nó chỉ chuyển dữ liệu cũ từ kho nóng sang kho lạnh. Chi tiết vòng đời:

- **Nóng**: `session_events` trong Postgres — append-only, `seq` tăng dần theo
  phiên (advisory lock theo session), ghi realtime theo từng mốc của lượt và
  chốt thêm ở settle trong savepoint (lỗi ghi log không làm hỏng lượt chat).
- **Lạnh**: phiên idle quá `SESSION_EVENT_COLD_AFTER_DAYS` (90) được export toàn
  bộ events ra file JSONL+Gzip kèm sha256 vào storage backend sau giao diện
  injectable (hiện là file local trên volume `SESSION_EVENT_ARCHIVE_ROOT`;
  production compose đã mount volume riêng), ghi mục lục vào
  `session_event_archives`, kiểm chứng đọc lại + đối chiếu sha256 rồi mới thay
  payload nặng ở kho nóng bằng khung tối thiểu
  (`{"archived": true, "archive_key": …, "seq": …}`). Hàm
  `load_archived_session_events` đọc lại và kiểm sha256 trước khi trả events.
- **Purge tầng hai**: payload của `loop.*`/`tool.*` quá
  `SESSION_EVENT_PAYLOAD_RETENTION_DAYS` (180) bị thay bằng `{"purged": true}`;
  xoá hẳn dòng chỉ xảy ra với phiên đã soft-delete đủ ngưỡng — không bao giờ
  xoá mù theo tuổi của phiên đang hoạt động.
- **Lịch chạy** (Celery beat trong `app/tasks/celery_app.py`): backfill events
  cho phiên cũ mỗi 3.600s (idempotent theo message, thứ tự theo chuỗi
  `parent_id`), archive lạnh lúc 00:00 UTC và purge payload lúc 01:00 UTC
  bằng lịch crontab (không trôi giờ theo từng ngày).
  Tắt hồi bằng `SESSION_EVENT_ARCHIVE_ENABLED=false` và/hoặc gỡ beat; CLI thủ
  công ở `scripts/retention_session_events.py` (dry-run là mặc định).

## Event log và projector

`session_events` là log bền vững có thứ tự cho mọi lượt chat: `turn.started`,
`message.user`, `scope.decision` (mode Thường), `loop.tool_step_frozen`,
`loop.model_request`/`loop.model_response` (phân biệt model yêu cầu và model
thực tế đã phục vụ), `tool.call`/`tool.dispatch`/`tool.result` (gồm cặp tổng
hợp `ABORTED_BEFORE_DISPATCH`/`TOOL_OUTCOME_UNKNOWN` khi hủy giữa chừng),
`loop.round` (`narration|finish|settlement|forced_finish`), `history.checkpoint`,
`message.assistant`, `turn.finished`. Tra cứu qua
`GET /api/v1/chat-sessions/{session_id}/events` (lọc theo `run_id`/`after_seq`,
kiểm tra chủ sở hữu) và hiển thị trên Loop Inspector (tóm tắt lượt, timeline
gom theo round, cập nhật live khi đang chạy).

Projector từ log (`project_messages_from_events`) dựng lại hội thoại cho free
loop theo hai neo: `branch_message_ids` (chuỗi parent mà preparer đã chọn cho
lượt hiện tại) thắng mọi thứ tự khác; không có branch ids thì đi theo chuỗi
`parent_message_id` trong payload; checkpoint bao phủ xa nhất thay thế mọi
message tới hết `covered_through_id`. Từ pha B, mode Thường dùng bản chiếu từ
log làm nguồn chính sau cờ `HISTORY_EVENT_PROJECTOR_ENABLED` (mặc định bật ở
môi trường hiện tại), fallback tức thì về projector cũ từ `chat_messages` khi
log rỗng/lỗi/không xác định được branch; shadow-compare vẫn chạy song song để
metrics `session_event_projector_shadow_total` tiếp tục có dữ liệu. Grounded
(Tài liệu) không đọc cờ này.

Cold archive không làm mất lịch sử chiếu: projector đọc các archive đã
sha256-verify và ghép với event nóng theo `seq`. Endpoint
`GET /api/v1/chat-sessions/{session_id}/events` cũng trả payload đầy đủ từ
archive thay vì stub nóng. Candidate archive chỉ gồm phiên còn event chưa được
archive; retention purge payload chạy theo batch/cursor và bỏ qua stub có sẵn.

Metrics vận hành bổ sung: `history_compaction_total` phân biệt LLM/extractive
fallback, `history_checkpoint_io_errors_total` đếm lỗi checkpoint,
`overflow_recovery_total` ghi nhận detected/recovered/failed,
`session_event_writes_total` theo dõi lỗi ghi realtime và
`session_event_lifecycle_total` ghi kết quả Celery backfill/archive/purge.

## Những gì đã làm mà trước đây chưa được nhắc riêng

- **Gateway đóng dấu route thực tế vào chunk** (`openai / gpt-4o-mini-2024-07-18`
  khác với model yêu cầu `gpt-4o-mini`) để Inspector phân biệt được model yêu
  cầu và model đã phục vụ, kể cả khi gateway fallback sang route khác.
- **Streaming delta theo token ở native route** (route không native vẫn buffer
  để JSON-action không lộ ra giao diện) và **tool history trung thực hơn**
  (trần lưu 4.000 ký tự + anchor lượt bị hủy cho projector).
- **Scope-gate của Thường** với chính sách theo project
  (`off|doc_creative|research|open` trong `projects.settings`), classifier thấy
  tối đa 20 tên tài liệu, fail-closed với platform key / fail-open với BYOK.
- **Slash theo mode** (`applicable_modes` khai báo ở backend, lọc cả ở popup
  lẫn khi resolve lệnh) và việc loại bỏ `/cite` khỏi mọi bề mặt người dùng
  (popup, typed-prefix, chip composer) trong khi mặc định trích dẫn ở mode Tài
  liệu vẫn là `verified`; hàng cài đặt trích dẫn trong Settings bị khoá dạng
  thông tin.
- **SaC ẩn mặc định ở cả UI lẫn API** (bỏ khỏi `AGENT_MODES_ENABLED`), code vẫn
  giữ để bật lại bằng cấu hình khi có sandbox runner.

## Thứ tự đọc liên quan

`docs/followup-history-architecture.md` (phân loại follow-up/meta + compaction
nền), `docs/normal-free-loop-pattern.md` (pattern free loop + trạng thái từng
đợt triển khai), `docs/compaction-checkpoint-prod-plan.md` (kế hoạch lưu
checkpoint), `docs/session-events-v2.md` (event log v2).
