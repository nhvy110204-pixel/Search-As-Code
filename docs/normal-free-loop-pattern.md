# Pattern: Normal mode — vòng lặp tự do (free loop)

Ngày lập: 2026-12-25. Trạng thái: **PATTERN — chưa triển khai code**.
Mục đích: trích xuất pattern "Normal" từ hai dự án mẫu và ánh xạ sang
nền tảng hiện có của dự án này (mode registry, agent loop runner, tool
registry, provider adapters) để mode Thường chạy một loop tự do đúng nghĩa,
tách bạch với mode Tài liệu grounded (facet pipeline hiện tại).

Đúng như cách gọi: **Normal của hai dự án mẫu chính là free loop** —
DeepTutor mặc định routing về capability `chat` ("exploring → responding,
single agentic loop"), DeepSeek Harness không có khái niệm mode mà toàn bộ
hệ thống là một ReAct loop (`agent-loop`: call model → run tools → repeat).
Cả hai không có bước phân loại câu nối tiếp/meta riêng.

## 1. Pattern lõi rút ra từ hai dự án mẫu

### 1.1. Một hội thoại duy nhất, append-only trong lượt

DeepTutor `_build_loop_messages` (`deeptutor/agents/loop/pipeline.py:480-570`)
nêu rõ trong docstring: *"Build the turn's ONE conversation. The loop appends
each round (assistant + role=tool results) to this list"*. System prompt được
dựng một lần và giữ **byte-stable** suốt lượt (giữ prompt-cache prefix); phần
thay đổi theo thời gian (runtime snapshot, summary nén) chỉ được **append ở
cuối** như các user message có gắn snapshot-name để thay thế phiên bản cũ —
không bao giờ viết lại các byte đầu đã gửi. KB seed ("Tài liệu" với họ) cũng
đi trong trailing user message chứ không nhét vào system prompt.

Harness tương đương: system prompt assembly theo sections mỗi step nhưng
thay đổi chỉ append update; sau compaction mới rebuild lại head ở attempt
kế tiếp (`packages/core/agent-loop/README.md:122-124`, `system-prompt`).

### 1.2. Ngữ nghĩa vòng lặp: round không gọi tool = finish

`deeptutor/agents/loop/agent_loop.py:1-22` định nghĩa:

- Mỗi round là một lần gọi LLM; text của round stream trực tiếp cho người
  dùng và **giữ nguyên trong đáp án theo thứ tự đã viết**.
- Round **có** gọi tool = phần *commentary/narration* ("sắp làm gì và vì
  sao"), loop tiếp tục, tool work hiển thị inline bên dưới — không retract.
- Round **không** gọi tool = *finish*, đóng đáp án, loop kết thúc. Model tự
  quyết đã xong; round đầu không gọi tool nào là fast path "không cần khám phá".
- Ngân sách khám phá cạn mà model vẫn còn gọi tool: vào **settlement phase**
  có giới hạn (tối đa 3 round, tool vẫn khả dụng cho việc dở dang), sau đó một
  round tool-less cuối bị ép buộc (hard finish) kèm instruction đóng lượt.

Harness cùng hình: cancel giữa chừng vẫn giữ text đã phát (kèm anchor
`interrupted: true` để lượt sau thấy đúng phần người dùng đã thấy).

### 1.3. ToolStep đóng băng cho từng step

Trước mỗi model step, loop "chụp" danh sách tool khả dụng thành một
`ToolStep` (`packages/core/tools/README.md:85`): bước chạy chỉ thực thi đúng
các definition đã chụp; tool đăng ký/thay thế giữa chừng chỉ có hiệu lực từ
step sau; gọi tên không có trong step thì fail kèm liệt kê entries gọi được.
DeepTutor tương đương ở tầng lượt: tính enabled tools một lần, kiểm tra
native tool-calling trước khi gửi schemas, và **giữ nguyên thứ tự tool đã
admit ở lượt trước** để prompt ổn định (`pipeline.py:409-421`).

### 1.4. Model-visible ⟺ được lưu bền (logged)

Nguyên tắc xuyên suốt của Harness (AGENTS.md): mọi thứ đến được model request
phải tái dựng được từ session log — input được ghi log **trước** khi derive
message gửi đi. Tool call chưa kịp dispatch khi cancel được ghi cặp
`tool/call` + kết quả tổng hợp `ABORTED_BEFORE_DISPATCH`; kết quả chưa kịp
ghi nhận thì lượt sau nhận cặp `TOOL_OUTCOME_UNKNOWN` để không tự động chạy
lại thao tác không rõ kết cục. DeepTutor cùng tinh thần qua archive/snapshot
và model_history bền vững trong session store.

### 1.5. Projection tách khỏi lưu trữ

Cả hai đều tách bạch: **lưu** (session log / session store) khác **chiếu**
(derive messages cho request). Harness: `deriveMessages()` từ Session history
kèm header đóng băng; DeepTutor: `ContextBuilder` dựng `UnifiedContext`
(session store → conversation_history + summary) rồi pipeline mới biến thành
list messages. Nhờ vậy compaction chỉ thay đúng một snapshot nằm cuối danh
sách (DeepTutor) hoặc rebuild head sau summary (Harness) mà nền cũ nguyên vẹn.

### 1.6. Mode/capability là manifest đóng băng, về cùng một envelope kết quả

DeepTutor: capability mặc định là `chat`; mọi capability đều hội tụ về
`emit_capability_result()` (payload + cost summary thống nhất). Harness:
không có mode, hợp thành từ plugins/preset. Điểm chung để học: **một turn =
một envelope kết quả duy nhất** bất kể nhánh thực thi nào chạy.

### 1.7. Khi provider không hỗ trợ native tool-calling

DeepTutor kiểm tra năng lực trước khi chọn đường native, có lớp request-compat
(rescue forced-tool-choice/schema không được hỗ trợ) và fallback DSML-text.
Harness validate qua adapter `prepareCall` trước khi dispatch. Bài học chung:
loop chỉ được phép nhìn thấy tool calls đã hoàn thiện ở một shape chuẩn duy
nhất, phần bẩn của từng provider xử lý ở cổng gateway.

## 2. Ánh xạ sang dự án này

| Phần tử của pattern | Hai dự án mẫu | Dự án mình — đã có | Còn cần làm cho mode Thường |
|---|---|---|---|
| Một hội thoại append-only | `_build_loop_messages` / `deriveMessages()` | `preparer` đã dựng `messages` + `conversation_history` từ nhánh DB; checkpoint summary đã lưu bảng riêng | Projection mới: `[system, checkpoint snapshot, …message các lượt completed dạng {role,content,tool_calls}…, trailing runtime snapshots, tin hiện tại]` — cùng một list reference được loop append trong lượt |
| Ngữ nghĩa round/finish | Không gọi tool = finish; narration giữ nguyên; settlement + hard finish | `AgentLoopRunner` đã có max_turns/tool budget/budget profile; stream đã có `message.delta` | Thêm strategy `FREE_LOOP`: bỏ planner/facet/citation_validator khỏi đường đi; stream mọi round text (narration lẫn finish), hết budget thì settlement tối đa 3 round rồi ép một round tool-less kèm finish instruction |
| ToolStep đóng băng | Chụp tool trước step, thứ tự ổn định cả lượt | `compose_enabled_tools` tính đầu lượt + `execute_batch` kiểm mount từng call; `supports_tool_calling` gate ở gateway | Đóng băng danh sách **và thứ tự schema** trong snapshot của lượt (giống DeepTutor giữ admitted order); tool mới mount giữa chừng chỉ hiệu lực từ lượt sau |
| Logged ⟺ visible | Session log là nguồn duy nhất, có cặp kết quả tổng hợp khi gián đoạn | Tool calls có audit (`ToolCallAuditService`) + stream events có seq, nhưng **branch history chỉ lưu user/assistant** | Ghi tool call/result vào lịch sử phiên (message metadata hoặc bảng con) để projector lượt sau tái dựng được; stream bị hủy thì lưu anchor text đã phát như Harness |
| Projection vs lưu trữ | ContextBuilder / derive | `_load_branch_history` (parent chain, COMPLETED, cap 30) + checkpoint bảng | Giữ nguyên nguồn DB; chỉ thêm bước projector dùng cho riêng mode Thường (mode Tài liệu giữ đường facet như hiện nay) |
| Manifest mode | Capability `chat` mặc định, envelope chung | `ModeDefinition`/`ModeSnapshot` đóng băng + preferences payload + dropdown data-driven phía frontend | Thêm mode mới (xem §3) với `loop_strategy=FREE_LOOP`, `tools_used` = nhóm model-callable không bắt buộc, stages tối thiểu; kết quả vẫn về `message.done` như cũ |
| Provider không có native tools | Request-compat + fallback text | Đã đủ: catalog `supports_tool_calling`, gateway probing + nhớ route lỗi, JSON-action fallback trong `tool_calling.py` | Giữ nguyên; loop chỉ nhận completed tool calls shape chuẩn `{index,id,name,arguments}` như hiện tại |
| Ask-user giữa lượt | DeepTutor `ask_user` pause/resume trong-protocol; Harness approval pipeline | Đã có interaction broker + UI takeover (PlanReview/QuestionComposer) | Dùng lại nguyên vẹn cho mode Thường (tool `ask.user` đã nằm trong catalog) |

## 3. Đề xuất định nghĩa mode Thường trong dự án này

Giữ nguyên ngữ nghĩa đã phát hành của `normal` (đang là grounded facet
pipeline — đổi nghĩa sẽ vỡ client/test/preferences hiện tại) và thêm mode
mới theo đúng khung registry sẵn có:

```python
AgentMode.CHAT = "chat"   # nhãn UI: "Thường"

ModeDefinition(
    id=AgentMode.CHAT,
    display_name="Thường",
    stages=("model_loop",),               # không planner/facet/citation_validator
    loop_strategy=LoopStrategy.FREE_LOOP, # strategy mới trong AgentLoopRunner
    tools_used=(),                        # suy từ mount policy theo cờ của phiên,
                                          # không đóng băng cứng danh sách tool
    budget_profile=BudgetProfile(max_turns=10, tool_call_budget_per_run=12, ...),
    approval_gates=("ask_user",),         # tái dùng interaction broker hiện có
    fallback_route="direct_rag_fallback", # provider yếu -> JSON-action, rồi plain rounds
)
```

Quy tắc vận hành của mode Thường theo pattern mẫu:

1. **Không classifier, không facet, không verifier, không semantic cache** —
   lịch sử vào prompt dạng messages thật nên meta/follow-up tự giải quyết;
   cache tắt vì đáp án phụ thuộc toàn bộ diễn biến hội thoại.
2. **Tool là tùy chọn thật sự**: `retrieval.*`/`document.*`/`web.*` chỉ xuất
   hiện khi mount policy cho phép (project có tài liệu, user chưa tắt, route
   hỗ trợ native tools hoặc fallback JSON-action); model tự quyết gọi hay
   không — đây chỉ là mode Thường, mode Tài liệu mới là nơi bắt buộc cite.
3. **Kết thúc do model**: round không tool = finish; narration của các round
   trước giữ nguyên trong đáp án (streaming + lưu một assistant message duy
   nhất cho cả lượt, kèm các tool records riêng).
4. **Ngân sách cứng**: hết `max_turns`/tool budget → tối đa 3 round settlement
   (tool thu hẹp còn các tool đã dùng/ask_user) → một round tool-less cuối bị
   ép với finish instruction; quá nữa thì dừng và trả phần text đã có.
5. **Lịch sử tool là một phần của hội thoại**: projector lượt sau tái dựng
   cả cặp tool-call/tool-result; lượt bị hủy giữa chừng lưu anchor text.
6. **Slash đi kèm tự nhiên**: lệnh gắn mode (kiểu `/chat`) dùng đúng cơ chế
   `CommandDefinition.mode` hiện có; lệnh gắn `citation_mode=verified` chỉ có
   ý nghĩa ở mode Tài liệu và sẽ bị mode Thường bỏ qua có ghi log.

## 4. Khác biệt cố ý so với hai dự án mẫu

- **Nguồn lưu**: DB Postgres theo nhánh `parent_id` thay vì session log
  file/SQLite — giữ nguyên, đây là lợi thế production (nhiều replica, backup)
  và projector chỉ là tầng đọc mới.
- **Không bê theo** inbox/fork/PTC của Harness hay hệ capability 10 loại của
  DeepTutor; chỉ bê 5 nguyên tắc lõi: một hội thoại append-only, finish do
  model quyết, ToolStep đóng băng, logged ⟺ visible, projection tách lưu trữ.
- **Provider lạ của BYOK**: tận dụng cổng năng lực + JSON-action fallback sẵn
  có thay vì DSML-text của DeepTutor.
- **Checkpoint**: dùng lại bảng `chat_history_checkpoints` + trigger theo cửa
  sổ model đã deploy, đưa vào hội thoại như một snapshot đầu danh sách — không
  cần cơ chế compaction mới cho riêng mode Thường.

## 5. Thứ tự áp dụng khuyến nghị (khi triển khai thật)

1. **Projection trước, loop sau**: đổi cách dựng messages cho một nhánh
   thử nghiệm (flag riêng) mà chưa đổi runner — đo chất lượng trên bộ câu
   hỏi vàng (meta/follow-up/câu thường) so với đường classifier hiện tại.
2. **FREE_LOOP trong runner** sau flag: ToolStep đóng băng, ngữ nghĩa
   round/finish, settlement + hard finish.
3. **Lưu tool history** vào phiên và mở rộng projector; xử lý anchor/kết quả
   tổng hợp khi hủy/stream lỗi.
4. **Mở mode cho người dùng**: thêm id `chat` vào registry/preferences,
   nhãn + mô tả + icon phía frontend (dropdown vốn data-driven), DTO lệnh
   nếu thêm `/chat`.
5. **A/B rồi mới định mặc định**: so latency/chi phí/token và độ đúng trên
   bộ câu hỏi vàng; mode Tài liệu (facet pipeline hiện tại) giữ nguyên làm
   đường grounded, không thay thế trong đợt này.

## Nguồn tham chiếu

- DeepTutor: `deeptutor/agents/loop/pipeline.py`
  (`run`, `_build_loop_messages`, `_compose_enabled_tools`),
  `deeptutor/agents/loop/agent_loop.py` (ngữ nghĩa round/settlement),
  capability `chat` là mặc định trong `runtime/orchestrator`.
- DeepSeek Harness: `packages/core/agent-loop/README.md` (mục step flow +
  persistence), `packages/core/tools/README.md` (ToolStep đóng băng),
  `packages/core/system-prompt/README.md` (assembly theo sections).
- Dự án này: `app/services/agent/modes/{contract,registry,router}.py`,
  `app/services/agent/runtime/loop.py`, `app/services/agent/tools/{contract,mount,registry}.py`,
  `app/core/llm/catalog.py` (`supports_tool_calling`),
  `app/services/llm/gateway.py` (probing), `docs/followup-history-architecture.md`.

## 6. Trạng thái triển khai (MVP)

**MVP đã implement** (backend, chưa commit): mode `chat` ("Thường",
`AgentMode.CHAT` + `LoopStrategy.FREE_LOOP`, budget 8 rounds / 10 tool
calls, gate `ask_user`) chạy nhánh `_run_free_loop` trong
`AgentLoopRunner` — một hội thoại append-only từ system + lịch sử đã
chiếu + tin hiện tại, ToolStep đóng băng một lần đầu lượt, round không
tool = finish, tối đa 3 round settlement + 1 round tool-less ép buộc
kèm finish instruction. Route không native đi JSON-action fallback sẵn
có (kết quả tool về dạng text), không có parser mới. Tool history được
lưu rút gọn (đã sanitize như audit summary) vào
`metadata_["tool_records"]` của assistant message qua
`outcome.mark_completed(extra_metadata=...)`; projector
(`project_tool_history` trong `tools/tool_calling.py`) tái dựng cặp
tool-call/tool-result cho lượt sau trên route native, bỏ qua phần tool
trên route không native. Mode Thường bỏ qua follow-up classifier và
semantic cache ở `prepare_stream` (mode Tài liệu/`normal` giữ nguyên);
không gọi planner/facet/citation_validator/finalizer/memory_extractor.

**Scope gate + nhãn Tài liệu (đã triển khai, chưa commit):** mode
`normal` đổi nhãn hiển thị thành “Tài liệu” (id kỹ thuật `normal` giữ
nguyên; `registry.py` cả `_normal_definition`/`_legacy_normal_definition`
và `_MODE_LABELS` trong preferences). Mode Thường bị giới hạn phạm vi
theo project qua `projects.settings["chat_mode_policy"]`
(`off|doc_creative|research|open`, thiếu/sai → `doc_creative`;
`app/services/chat/scope_gate.py::resolve_chat_mode_policy`, đọc ở
`prepare_stream` từ project entity đã load). Trước free loop, policy
≠ `open` chạy một lần phân loại nhỏ (temp 0, ≤200 tokens,
`scope_classify_system.txt`): `meta` luôn qua; `in` gồm cả sáng tạo
*trên* tài liệu (và nghiên cứu web liên quan khi `research`); `out` (hoặc
lỗi classifier) bị chặn. Lỗi parse/provider/timeout: **fail-closed**
khi dùng platform key, **fail-open** khi có BYOK (`effective_key_id`).
Policy `off` chặn mọi lượt chat mà không gọi classifier; gate tắt bởi
`HISTORY_SCOPE_GATE_ENABLED` thì không gọi classifier (nhưng policy
`off` của project vẫn chặn). Lượt bị chặn đi qua cơ chế
`followup_mode="scope_blocked"` + `scope_block_reason`: stream trả
message cố định (không LLM/không retrieval/không cache),
`execution_mode="scope_refusal"`, `citations=[]`, persist như turn
hoàn thành. Lớp phòng thủ thứ hai trong free loop: ToolStep đóng băng
loại `sandbox.exec` (mọi policy ≠ `open`), `doc_creative` loại thêm
`web.search`/`web.fetch`, `research` giữ `web.search` loại `web.fetch`
(chỉ lọc snapshot cục bộ, không sửa mount policy dùng chung); policy
≠ `open` thêm system message phạm vi ở đầu hội thoại
(`open` giữ nguyên schemas như cũ — sandbox khi đó vẫn theo cờ mount
hiện có). Classifier nhận thêm tối đa 20 tên tài liệu của project
(`Document.file_name`, mới nhất trước) cùng tên project để giảm chặn
nhầm câu hỏi factual không mang neo “dựa trên tài liệu”. Chưa làm:
admin UI/frontend cho policy, migration (dùng JSONB `settings` sẵn có).

**SaC mặc định tắt + toggle trích dẫn không dính lỗi (đã triển khai,
chưa commit):** `sac` bị loại khỏi `AGENT_MODES_ENABLED` mặc định —
preferences báo `available=false`, mode lạ/tắt bị bỏ qua về mặc định;
muốn dùng lại chỉ cần thêm `"sac"` vào setting lúc deploy (kèm sandbox
runner đã có trong compose production). Ở frontend, toggle kiểm chứng
trích dẫn không bị mutate khi chuyển sang Thường: lượt chat gửi
`citation_mode=off` tại thời điểm gửi, quay lại Tài liệu vẫn giữ lựa
chọn verified của user.

**Production hardening (đã triển khai, chưa commit):** ba cải tiến
theo mẫu DeepTutor/Harness. (1) *Stream delta theo token ở native
route:* khi route native, `_run_free_loop` phát từng chunk
`message.delta` ngay khi nhận (kể cả round forced tool-less cuối) và
đánh dấu round đã emit trực tiếp để không emit lại cuối round; narration
vẫn đi trước `_execute_free_loop_actions` như cũ. Route không native
(JSON-action) giữ nguyên buffer vì text có thể là JSON action. Đánh đổi
đã ghi nhận trong code: native route chấp nhận rủi ro model yếu tự in
JSON action/DSML ra text, không lọc. (2) *Độ trung thực tool history:*
`result_summary` lưu tới trần 4000 ký tự
(`_TOOL_RECORD_RESULT_MAX_CHARS` trong `loop.py`; kết quả lớn hơn đã bị
registry spill/chặt ở tầng thực thi, và trần này là trần lưu trữ —
ToolMessage trực tiếp trong lượt vẫn giữ cap riêng 3000). Anchor lượt
bị hủy: preparer có đường hẹp riêng
(`_load_interrupted_assistant_anchor` + cờ
`include_interrupted_assistant_anchor`, chỉ `stream.py` bật cho mode
`chat`) chèn đúng một entry `_interrupted: true` của assistant
FAILED gần nhất vào `history_context` theo đúng chronology (ngay sau
user cha của nó), kèm `tool_records`/`tool_order` đã lưu;
`project_tool_history` chiếu entry này như entry thường, không chạy lại
tool nào. `_load_branch_history` và provider `messages` giữ nguyên
COMPLETED-only nên mode grounded không đổi hành vi. Các đường settle
cancelled/failed/disconnected trong `stream.py` truyền
`tool_records`/`tool_order` của lượt (qua holder run_state) xuống
`outcome.mark_*` (đã nhận thêm `extra_metadata` tùy chọn) để anchor có
dữ liệu thật, kèm fallback content từ `final_answer` khi
`content_parts` trống trên native path. (3) *Ổn định prefix:* thứ tự
wire-name của ToolStep đóng băng được lưu thành `tool_order` trong cùng
`extra_metadata` khi persist assistant (không ghi lên session row);
preparer đính `tool_order` vào entry tương ứng; lượt chat sau lọc
policy trước rồi mới sắp xếp lại schemas (và mounted list) theo thứ tự
lượt trước, tool lạ nối cuối theo thứ tự compose — tool bị policy loại
không bao giờ quay lại. *Trailing snapshot cho checkpoint (khảo sát,
không triển khai):* trong `conversation_history` không tồn tại một
entry tóm tắt thuần túy — khối compacted chỉ là một system message
trong provider `messages` của đường grounded, còn các lượt cũ đã bị
bóc thành entry excerpt riêng lẻ (`role`/`content` rút gọn) theo đúng
thứ tự thời gian trong `history_context` cho projector. Việc tách các
excerpt đó thành một snapshot đặt cuối (ngay trước directive) sẽ phá
chronology và tách `tool_records` khỏi lượt của chúng, nên giữ nguyên
vị trí hiện tại; chỉ phần (a) tool_order được thực hiện.

**Session event log v1 — shadow/append-only (đã triển khai, chưa commit;
migration `a7c3e9d2f401` đã áp lên DB dev hiện tại):** bảng additive mới `session_events`
(migration `a7c3e9d2f401`, down_revision `d5a9c2e7f401`; model
`app/models/session_event.py` — plain `Base`+`UUIDMixin`, không
soft-delete/audit metadata) là log bền vững có thứ tự cho mọi lượt chat:
`id`, `session_id` FK cascade, `run_id` index **không FK** (xóa run không
vỡ log), `seq` BigInteger `UNIQUE(session_id, seq)`, `event_type`,
`payload` JSONB, `schema_version`, `created_at`. Ghi qua
`app/services/chat/session_events.py::append_session_events` trong đúng
transaction của caller (không tự commit): PostgreSQL lấy
`pg_advisory_xact_lock(hashtext(session_id))` rồi cấp `MAX(seq)+1` tăng
dần trong batch, dialect khác dùng `MAX+1` thuần; payload được cắt mọi
chuỗi >8000 ký tự (đệ quy nông, có cờ `truncated: true` ở tầng payload).
Nguồn sự kiện hai lớp theo thời gian thực: (a) free loop giữ một list
`values["session_events"]` duy nhất và append theo diễn biến —
`loop.tool_step_frozen` (mounted wire names, excluded theo policy,
native_supported, chat_mode_policy, tool_order) lúc đóng băng ToolStep,
`tool.call` trước khi thực thi/`tool.result` sau khi có kết quả (args đã
sanitize như tool_records), `loop.round` khi round đóng (kind
`narration|finish|settlement|forced_finish` theo precedence forced >
settlement > có-actions > finish, kèm text_chars/duration_ms đo bằng
`time.monotonic` quanh model+thực thi, native, tool_calls đã có status),
`loop.settlement_entered {reason: rounds|tool_budget}` đúng một lần lúc
chuyển trạng thái, `loop.forced_finish` khi vào round ép; (b) điểm nối
settle duy nhất `ChatStreamOutcomeHandler._update_outcome` nhận tham số
tùy chọn mới `session_events` trên các hàm `mark_*` (caller cũ không
truyền = không ghi, hành vi nguyên vẹn) và bọc quanh phần giữa đó:
`turn.started` + `message.user` (nội dung từ chính user row đã persist
trên cùng UnitOfWork, fallback tin cuối của prepared; thiếu sạch thì bỏ
qua chứ không bịa), `scope.decision` **chỉ khi lượt bị scope-blocked**
(prepared không mang scope chi tiết hơn), `message.assistant`
(tool_records_count, execution_mode khi biết từ task context),
`turn.finished` (status completed/failed/cancelled/disconnected phân
biệt cancelled/disconnected theo error_code, kèm token khi điểm nối có).
Stream truyền runner list (hoặc `[]` cho meta/refusal/fallback/worker-lost)
ở mọi điểm settle; nếu đường settle không có `tool.call` trong phần giữa
mà vẫn có sanitized tool_records thì outcome tự tổng hợp cặp
tool.call/tool.result ở đuôi để không mất và không trùng. **Fail-safe:**
append chạy trong savepoint (`db.begin_nested()`) của chính transaction
outcome — lỗi ghi log chỉ rollback savepoint, message/run/task đã settle
vẫn commit như cũ, lỗi được log warning kèm run_id. Tra cứu:
`GET /api/v1/chat-sessions/{session_id}/events` (handler trong
`app/api/controllers/chat.py`, router riêng đăng ký ở `routers.py`;
ownership theo pattern session-setter — khác chủ sở hữu trả 404; query
`run_id`/`after_seq` mặc định 0/`limit` mặc định 200 trần 1000; DTO
`SessionEventsResponse` trong `app/schemas/dto/chat.py`). **Giới hạn v1:**
projector hiện tại **không** đọc từ log này — `chat_messages` vẫn là
nguồn cho grounded/free-loop path, log chỉ để ghi + tra cứu làm nền cho
projector sau này (đúng vai trò shadow); không backfill lịch sử; lượt
trúng semantic cache (replay ngay ở `prepare_stream`, không qua outcome)
chưa được ghi; round bị hủy/lỗi LLM giữa chừng không có `loop.round`
(round chỉ đóng được ghi, các event trước đó như tool.call đã chạy vẫn
được lưu khi anchor settle); `scope.decision` chỉ có nhánh blocked.
Migration `a7c3e9d2f401` đã được main agent áp lên DB dev hiện tại và kiểm chứng
bằng một lượt Thường thật (chuỗi seq 1..9 đầy đủ từ `turn.started` tới
`turn.finished`).

**Projector từ event log — pha A: shadow-compare + backfill + chuẩn bị
cutover (đã triển khai, chưa commit; CHƯA cutover mặc định):**
`app/services/chat/event_projector.py` có thêm projector LangChain thật
`project_messages_from_events(events, registry=, native_supported=)`:
sắp xếp theo `seq`, bỏ qua event điều khiển (`loop.*`/`turn.*`/
`scope.*`/`cache.hit`), mỗi lượt thành một `AIMessage` kèm cặp
`tool_call`/`ToolMessage` dựng từ `tool.call`/`tool.result` trước nó —
khớp ngữ nghĩa `project_tool_history` (route không native bỏ cặp tool;
args chuẩn hoá qua cùng `_args_summary` của `tool_records`, kết quả cắt
4000 ký tự). Cặp lệch được đóng tổng hợp đúng như settle:
`TOOL_OUTCOME_UNKNOWN` khi đã có `tool.dispatch`, ngược lại
`ABORTED_BEFORE_DISPATCH`; `tool.result` tổng hợp sẵn có trong log
chiếu nội dung là status của nó. Checkpoint/summary: **chưa có producer
nào trong log** (compaction vẫn ở preparer) nên projector bỏ qua —
chỉ khi xuất hiện các type `history.checkpoint`/`checkpoint.created`/
`compaction.checkpoint`/`message.system` mới chiếu thành
`SystemMessage` đúng vị trí tương đối; không bịa thêm. Độ phủ event
được mở rộng ở outcome builder (điểm settle duy nhất): `message.assistant`
giờ luôn mang `content` đã settle + `citations` cho **mọi** đường
(completed/cancelled/failed/disconnected/scope-blocked/meta/fallback),
không còn phụ thuộc `loop.model_request`; mọi `tool.call` chưa có
`tool.result` được đóng thêm kết quả tổng hợp trước `message.assistant`
(payload v1 vẫn bị cắt chuỗi 8000 ký tự ở `append_session_events`, v2
realtime giữ nguyên văn bản — đáp án >8000 ký tự ở lượt v1 do đó có thể
lệch content khi so sánh). Helper so sánh
`compare_projected_messages` normalize `(role, content gộp khoảng
trắng, tool_calls[(name, args)], tool_call_id)` rồi so theo thứ tự,
trả `{matched, differences:[{index, kind, detail ngắn không chứa nội
dung}], old_length, new_length}` với kind `missing_message`/
`extra_message`/`role_mismatch`/`content_mismatch`/`tool_mismatch`.
Trong `_run_free_loop`, khi dựng messages đầu lượt (mode Thường, chỉ
khi đã có events), bản cũ từ `conversation_history` +
`project_tool_history` vẫn được dùng thật và được shadow-compare với
bản từ log trên tối đa `CHAT_HISTORY_LIMIT` message mới nhất (cùng ngân
sách branch history hiện có); lệch thì log warning kèm `run_id` + tối
đa 3 kind đầu, không log nội dung. Metrics Prometheus
(`app/observability/metrics.py`): counter
`session_event_projector_shadow_total{result="match|mismatch"}` và
histogram `session_event_projector_build_seconds`. Cờ mới
`HISTORY_EVENT_PROJECTOR_SHADOW_ENABLED=True` (mặc định bật vì chỉ so
sánh; tắt là bỏ qua hoàn toàn, kể cả việc tải events ở
`prepare_stream`). Cutover đã nối sẵn nhưng **vẫn mặc định tắt**
(`HISTORY_EVENT_PROJECTOR_ENABLED=False` giữ nguyên): bật lên thì free
loop dùng bản từ log làm messages đầu lượt, rỗng/lỗi thì fallback bản
cũ có log rõ ràng; grounded/Tài liệu không đổi. Events được
`prepare_stream` tải bounded (chỉ các type projector đọc, mới nhất
trước, trần `CHAT_HISTORY_LIMIT × 20`) rồi truyền qua
`PreparedChatStream.history_events` → run values — lưu ý loader theo
phiên tuyến tính theo `seq` chứ **chưa lọc theo branch `parent_id`**,
nên session rẽ nhánh có thể báo mismatch (đúng bản chất shadow để đo).

**Pha B — cutover Thường sang đọc log làm nguồn chính (đã triển khai,
chưa commit ở đợt subagent; main agent hoàn thiện + kiểm chứng):**
ba điểm còn thiếu của pha A được xử lý tận gốc. (1) *Neo thư tự theo
branch:* mọi `message.user`/`message.assistant` giờ mang
`parent_message_id` lấy từ chính hàng đã persist tại điểm settle
(outcome) và cache-hit; projector nhận thêm `branch_message_ids`
(chuỗi parent mà preparer đã chọn cho lượt này, không walk lại) để chỉ
chiếu đúng nhánh theo đúng thứ tự hội thoại, kể cả khi `seq` settle
lệch thời gian; thiếu branch không xác định được thì fallback bản cũ,
không đoán. (2) *Checkpoint event thật:* đường chat ghi nhận
`last_history_checkpoint` khi compaction xảy ra (summary/covered-
through/count/version) và settle phát đúng một `history.checkpoint`;
projector chiếu nó thành message ngữ cảnh tại vị trí tương đối (over-
lapping windows chỉ giữ checkpoint bao phủ xa nhất). (3) *Cutover:*
`HISTORY_EVENT_PROJECTOR_ENABLED` mặc định **True** cho riêng mode
Thường — free loop dùng bản từ log, rỗng/lỗi/không xác định branch thì
fallback tức thì về bản cũ; shadow-compare vẫn chạy song song để
metrics tiếp tục có dữ liệu sau cutover, và tắt cờ là kill-switch về
đường cũ không cần redeploy. Grounded/Tài liệu không đọc cờ này.
Backfill script cũng đã sửa lỗi thứ tự theo chuỗi `parent_id` (trước
đây sắp theo `created_at` làm user/assistant bị đảo ở các phiên có
timestamp lệch) và ghi kèm `parent_message_id`; đã chạy lại trên DB
dev (xoá events backfill cũ sai thứ tự rồi backfill lại, idempotent).
Kiểm chứng live: hai lượt Thường liên tiếp (180 USD → follow-up 360
USD) đều đúng, log xác nhận lượt hai dùng bản chiếu từ log
(`cutover using log projection`). Giới hạn còn lại: payload v1 vẫn
cắt 8000 ký tự; loader branch lọc theo message_id của lượt hiện tại
nên các phiên rẽ nhánh sâu vẫn dựa vào fallback khi branch không xác
định sạch; projector cũ từ `tool_records` giữ song song làm fallback.
Backfill: `scripts/backfill_session_events.py` (`--dry-run`,
`--limit-sessions`, in `scanned/sessions_backfilled/skipped_existing/
messages/events`) tạo tối thiểu `turn.started`/`message.user`/
`tool.call`/`tool.result` (suy từ `tool_records`)/`message.assistant`/
`turn.finished` với `"backfilled": true` cho các message chưa có event,
idempotent theo message; **chưa chạy lên DB thật trong đợt này** (chỉ
test fake + `--help`). Ngưỡng cutover đề xuất cho pha B: đạt tối thiểu
500 lượt shadow liên tiếp `match` trên ≥50 phiên khác nhau, tỉ lệ
`mismatch` <0,1% trong cửa sổ 7 ngày gần nhất tại
`session_event_projector_shadow_total`, và 0 mismatch `content`/`tool`
chưa giải thích được trong 200 lượt gần nhất — khi đó mới cân nhắc bật
`HISTORY_EVENT_PROJECTOR_ENABLED` mặc định. Phần còn lại cho pha B:
bật mặc định sau khi đạt ngưỡng + dashboard/alert trên metric;
loader lọc theo branch (hoặc `run_id` theo chuỗi cha) để hết mismatch
giả ở session rẽ nhánh; event checkpoint/summary thật từ compaction
để projector thay được cả khối compacted; quyết định giữ/bỏ đường đọc
`tool_records` cũ khi đã cutover (hiện giữ song song làm fallback);
kiểm chứng lại trên DB thật bằng backfill + một lượt Thường thật.

**Vòng đời production của event log — cold archive + retention hai tầng
(đã triển khai, chưa commit; migration CHƯA áp):** một đường backfill duy
nhất (`scripts/backfill_session_events.py`, thứ tự `parent_id` qua
`_order_by_branch`/`backfill_one_session`) phục vụ cả CLI lẫn Celery task;
script phụ `scripts/session_event_maintenance.py` đã bị xoá (backfill trùng
không có thứ tự parent + export ad-hoc bị thay bởi service dùng chung
`app/services/chat/session_event_lifecycle.py`). Vòng đời ba tầng kiểu
DeepSeek Harness: (1) nóng — `session_events` như hiện tại; (2) archive
lạnh — phiên idle quá `SESSION_EVENT_COLD_AFTER_DAYS` (mặc định 90 ngày,
theo `max(created_at)`) được export toàn bộ events theo `seq` tăng dần ra
một file JSONL+Gzip, kiểm chứng đọc lại + sha256 khớp rồi mới ghi mục lục
`session_event_archives` (migration additive `c9d8e7f6a5b4`, model
`SessionEventArchive`: `archive_key` unique, `storage_backend`, `sha256`,
`bytes`, `event_count`, `seq_from`/`seq_to`, `status`, unique theo
`(session_id, seq_from, seq_to)`) và thay payload nóng bằng khung tối thiểu
`{"archived": true, "archive_key": …, "seq": …}` theo batch 500 (kể cả các
dòng khung `turn.started`/`message.user`/`message.assistant`/
`turn.finished` được giữ dòng nhưng payload bị stub — nội dung đầy đủ chỉ
còn trong archive, đọc lại bằng
`session_event_lifecycle.load_archived_session_events`, hàm này kiểm sha256
trước khi bung); chạy lại idempotent theo khoảng `seq` đã phủ. (3) purge
theo tầng — payload của events nặng `loop.*`/`tool.*` cũ hơn
`SESSION_EVENT_PAYLOAD_RETENTION_DAYS` (mặc định 180) bị thay bằng
`{"purged": true}`; xoá hẳn dòng events **chỉ** với phiên soft-deleted
(`is_deleted=true`, `deleted_at` qua ngưỡng) theo batch, không bao giờ xoá
theo tuổi của phiên đang hoạt động (mẫu DeepTutor: gắn với phiên đã xoá
mềm). Lịch Celery (`app/tasks/session_event_tasks.py`, `DatabaseTask`,
session riêng mỗi task, commit theo phiên, lỗi một phiên chỉ log + đếm
`errors` không dừng batch): backfill mỗi 3600s
(`backfill_session_events_task`, ứng viên chưa có message events trước,
phiên đã archive được nhận diện qua message_id trong archive để không
backfill trùng lên khung stub), archive lạnh mỗi 86400s, purge payload mỗi
90000s (lệch 1h với archive); cả ba route vào queue ingestion hiện có.
Storage thực tế: app code **không có** abstraction S3/MinIO nào (MinIO chỉ
tồn tại trong compose observability cho Langfuse), nên archive ghi qua
`LocalArchiveStorage` (giao diện `write_bytes`/`read_bytes` inject được)
vào `SESSION_EVENT_ARCHIVE_ROOT` (mặc định
`storage/session-event-archives`, compose production mount volume
`session_event_archive_data` cho worker/api) — giới hạn: độ bền bằng một
volume cục bộ, chưa có sao chép/đối tượng kho ngoài; muốn lên S3/MinIO chỉ
cần thay backend sau cùng giao diện đó. CLI vận hành mỏng trên cùng service:
`scripts/retention_session_events.py` (dry-run là mặc định, `--no-dry-run`
mới ghi, `--delete-rows` mới xoá dòng phiên soft-deleted). **Rollback:**
tắt archive bằng `SESSION_EVENT_ARCHIVE_ENABLED=false` (task thành no-op
có log, backfill/purge giữ lịch riêng), hoặc gỡ ba entry khỏi
`beat_schedule` trong `celery_app.py`; payload đã stub hoá không tự hồi
sinh (muốn khôi phục thì đọc archive bằng
`load_archived_session_events`). Giới hạn còn lại của đợt này: projector
chưa đọc archive (phiên hồi sinh sau khi bị stub sẽ dựa vào fallback
`chat_messages`); archive theo cả phiên khi idle chứ chưa theo khoảng
`seq` giữa chừng của phiên đang hoạt động; chưa có UI tra cứu archive;
migration `c9d8e7f6a5b4` mới tạo file, chưa áp lên DB nào.

**Compaction production — overflow recovery + `/compact` + checkpoint
mọi đường (đã triển khai, chưa commit):** ba khía cạnh cuối để compaction
đạt parity với hai dự án mẫu. (1) *Overflow recovery:* classifier thuần
`is_context_overflow_error` (`app/core/llm/retry.py`) nhận diện lỗi tràn
context theo họ `INVALID_REQUEST` (400/413/422) + cụm provider (OpenAI
"maximum context length"/`context_length_exceeded`, Anthropic "prompt is
too long", Google "input token count exceeds the maximum number of
tokens", và biến thể tương tự), đi qua cả chuỗi `__cause__`. Điểm nối duy
nhất bao quát grounded lẫn Thường là `AgentLoopRunner._run_scoped`: chụp
values đầu lượt, dispatch chạy trong `run_with_overflow_recovery`
(`app/services/chat/compaction_recovery.py`); khi gặp overflow thật và cờ
`HISTORY_COMPACTION_OVERFLOW_RECOVERY_ENABLED` (mặc định bật) đang mở,
hệ thống ép nén lịch sử ngay (`compact_history_entries_async`: giữ cặp
mới nhất nguyên văn, phần cũ qua LLM summarizer cắt từ config
`history_compaction_summarize` do `stream.py` tiêm theo cùng caller/cap
như compaction ở prepare, lỗi thì fallback extractive), khôi phục values
đầu lượt với lịch sử đã nén, gọi lại **đúng một lần**; lần hai vẫn
overflow hoặc khối nén không nhỏ hơn phần cũ thì trả lỗi gốc, không lặp,
không nuốt lỗi. Lượt thường không tốn thêm gì (rebuild chỉ chạy sau
overflow thật). Checkpoint của recovery đi vào `session_events` ở settle
với `reason: "overflow_recovery"`. (2) *Slash `/compact` thật:* lệnh
`compact` trong `app/services/agent/commands.py` đã available (áp dụng
`normal`/`chat`/`plan`, không `citation_mode`), DTO `chat.py` mở rộng
Literal/pattern để gửi được `commands=["compact"]`; `prepare_stream` phân
giải lệnh **trước** khi dựng lịch sử và truyền `force_compact` +
`reason="manual_compact"` xuống preparer (cửa sổ ép nén: cặp mới nhất
nguyên văn, mọi phần cũ vào khối nén; lịch sử chỉ có cặp mới nhất thì log
`nothing_to_compact` và trả lời bình thường). Lượt vẫn trả lời câu hỏi từ
lịch sử đã nén như thường lệ, không dừng ở bước nén. Frontend: hàng
`/compact` trong menu `+` (InputBar) bỏ khoá, parser/type của store và
`api.ts` nhận thêm `compact` để lệnh bấm được và gửi đi thật. (3)
*Checkpoint event đầy đủ ở mọi đường:* payload
`history.checkpoint` giờ luôn đủ `{content, summary,
covered_through_id, covered_count, version, reason}` với
`reason ∈ trigger|manual_compact|overflow_recovery` (preparer ghi reason
theo đường tạo khối; outcome chuẩn hoá payload thiếu reason thành
`trigger` để tương thích event cũ), và **mọi** lượt tạo khối nén đều phát
đúng một event tại settle — grounded lẫn Thường (cache-hit cũng ghi kèm
khi prepare đã nén); realtime head của đường chat và settle dùng chung
`missing_session_events` để không trùng. Projector phía đọc: checkpoint
bao phủ xa nhất **thay thế** mọi message tới hết `covered_through_id`
(đứng ở đầu bản chiếu), các message sau giữ nguyên văn; checkpoint cũ
không có `covered_through_id` giữ nguyên vị trí tương đối như trước.
Giới hạn còn lại của đợt này: recovery chỉ bao quát các đường lỗi nổi lên
tới `_run_scoped` (free loop, planner/reasoner của grounded) — overflow
bị nuốt trong finalizer/facet pipeline (trả refusal/fallback legacy như
hiện nay) và các lời gọi phụ (`_run_meta_answer`, direct-RAG fallback)
chưa được bọc recovery; compaction recovery nén trên bản entries trong
bộ nhớ chứ không ghi `chat_history_checkpoints` (lượt sau preparer tự nén
lại từ DB như thường); một lượt vừa trigger vừa overflow có thể có hai
event checkpoint (trigger ở realtime head + overflow ở settle) —
projector luôn chọn bản bao phủ xa nhất nên ngữ nghĩa chiếu không đổi.

Giới hạn còn lại: chưa có slash `/chat` hay DTO/frontend (mode chọn qua
field `mode` sẵn có); anchor bị hủy mới ở mức
"nearest FAILED + text/tool_records đã lưu được tới thời điểm settle":
chỉ một anchor gần nhất, và một lượt bị ASGI cancel trước khi runner
kịp cập nhật `final_answer` có thể thiếu chunk cuối đang stream dở
(cặp kết quả tổng hợp `ABORTED_BEFORE_DISPATCH`/`TOOL_OUTCOME_UNKNOWN`
đã có ở tầng event log/projector pha A, nhưng đường anchor cũ vẫn chỉ
lấy anchor gần nhất như trên); trailing
snapshot cho checkpoint không làm (lý do ở trên); checkpoint/
compaction giữ nguyên cơ chế hiện có, không có cơ chế nén riêng cho
mode Thường; Redis pha 3 không đụng tới. Mặc định vẫn là mode `normal`.
