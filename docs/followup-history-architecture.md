# Chat follow-up & history architecture

How multi-turn follow-up questions ("tóm tắt lại tôi đã hỏi những gì",
"cho 1 vài câu cụ thể được ko", "vậy nếu đi 8 ngày thì sao?") are handled:
history assembly, follow-up classification/rewrite, the meta-answer bypass,
and history compaction v2. Written for agents/devs extending the chat
pipeline — keep it in sync with `app/services/chat/{preparer,stream,followup}.py`.

## Problem this solves

The pipeline originally treated **every** user turn as a standalone document
question: the facet planner and retrieval only saw the current directive, and
the finalizer was instructed that prior conversation is "context, not
independent evidence" with factual follow-ups answered only from retrieved
evidence. Meta questions about the conversation itself therefore fell back to
retrieved documents (wrong-topic summaries) or abstention ("không có thông tin
trong các chứng cứ đã cho") even when the answer was in the previous turn.

Design sources (hybrid, deliberately not a wholesale adoption of either):

- **DeepTutor** (`deeptutor/services/session/context_builder.py`,
  `deeptutor/agents/loop/pipeline.py`): server-side history assembly per turn;
  one conversation list (system + history + snapshots + current user) is the
  model's context; history compaction via a stored LLM summary with a verbatim
  recent tail, newest turn always retained.
- **DeepSeek Harness** (`packages/compaction/compaction-basic`): structured
  compaction checkpoint (verbatim primary request, preserved facts/citations),
  recent tail kept verbatim, trigger driven by context pressure, summary
  folded forward instead of re-summarized from scratch.

What was **not** taken from either: their agent-loop/tool-on-demand execution
model. The facet pipeline + citation verifier remain the only path for factual
document questions, so the citation discipline (and its tests) is unchanged.

## Flow

```
user message
  -> ChatStreamPreparer.build_conversation_context (async path in stream service)
       branch history from DB (parent chain, COMPLETED msgs only)
       recent window verbatim + compacted block for older turns
  -> if history has an assistant turn:
       classify_followup: ONE small LLM call, strict JSON -> meta | rewrite | direct
       (no keyword heuristic gate — mirroring the reference loops, the model
        itself decides; a first turn with no assistant history skips the call)
       any failure -> direct (original directive, unchanged behaviour)
  -> meta:    answer from history via _run_meta_answer (no retrieval, no verifier,
              no semantic cache), persist like a normal completed turn
     rewrite: directive_text := rewritten standalone query -> existing pipeline
              (facet -> retrieval -> verifier -> cache keyed by rewritten query)
     direct:  existing pipeline untouched
```

Classification seam: `ChatStreamService.prepare_stream` in
`app/services/chat/stream.py`, **before** the semantic-cache lookup. The
rewrite replaces `messages[-1]` so `directive_text`, `query_hash`, cache
lookup/save and the facet pipeline all see the same standalone query.

## 1. History assembly (`app/services/chat/preparer.py`)

- Source of truth is the DB branch: `_load_branch_history` walks `parent_id`
  from the current message, same-session, non-deleted, COMPLETED only,
  capped by `CHAT_HISTORY_LIMIT` (30).
- Below the trigger: `_build_truncated_context` keeps newest messages verbatim
  within `CHAT_HISTORY_MAX_CHARS` (50000 chars incl. system prompt + current
  message). The trigger is **window-relative** (DeepTutor-style budget, ported
  `resolve_effective_context_window` in `app/core/llm/context_window.py`:
  known-windows dict, family markers, 16384 fallback, 1M cap), resolved via
  `_compaction_trigger_tokens(session_id)`:

  ```
  derived = min(max(256, effective_window * HISTORY_BUDGET_RATIO=0.35),
                HISTORY_PLAN_MAX_TOKENS=14000)
  trigger = min(derived, HISTORY_SUMMARY_TRIGGER_TOKENS=12000)  # legacy ceiling
  ```

  The session's model comes from its BYOK key (`llm_key_id` →
  `UserLLMKey.default_model`), falling back to `CHAT_MODEL_NAME`. For today's
  default `gpt-4o-mini` (128k window) the legacy 12000 ceiling still wins, so
  behaviour is unchanged; small-window models (e.g. `gpt-4`, 8192 → trigger
  2867) compact earlier instead of overflowing.
- Above the trigger: `_build_compacted_context` (async variant used by the
  stream service) keeps a **verbatim recent window** and replaces older turns
  with one compacted block message, oldest first.
  - `_select_compaction_window` explicitly guarantees the newest completed
    user+assistant pair stays verbatim even if it alone exceeds the budget
    (a trailing lone user message does not defeat compaction).
  - `ContextCompactor.compact_block` now truncates from the **head** (oldest
    lines dropped first). Previously `block[:8000]` kept the oldest lines and
    dropped the newest compacted turns — the tail-loss bug this fixes.
  - `history_context` entries for compacted turns carry the extractive excerpt
    (first 2 lines, ≤240 chars each, citation markers preserved) plus validated
    `citation_evidence` metadata, so later revalidation still works.

## 2. Compaction v2 (LLM checkpoint, DB-persisted, fold-in)

When tokens exceed the trigger and `HISTORY_COMPACTION_LLM_ENABLED` is on:

- An LLM summarizes the older span into the structured checkpoint defined in
  `app/services/agent/prompts/history_compaction_system.txt` (required
  sections preserved verbatim from the harness template, adapted to document
  QA: original request quoted verbatim, key facts with citation markers,
  decisions/constraints, pending items, current state). Rules: preserve exact
  numbers/names/markers, add nothing not in the source span.
- The checkpoint is persisted and **not** regenerated per request. All
  checkpoint IO (`_read_compaction_checkpoint` /
  `_write_compaction_checkpoint`, called via `asyncio.to_thread`) uses a
  **short-lived dedicated session** from
  `ChatStreamPreparer.checkpoint_session_factory` (default `SessionLocal`,
  injectable for tests) — never the request session (`self.db`), so its
  commit/rollback/thread-safety are unaffected; any failure rolls back only
  the dedicated session and fails open. Instances built via `__new__` in
  tests fall back to `SessionLocal` when the attribute is missing.
  `_resolve_session_model_name` still uses `self.db` (out of scope, main
  thread only).
- Persistence has two modes behind `HISTORY_CHECKPOINT_TABLE_ENABLED`
  (env setting, **default off**; see
  `docs/compaction-checkpoint-prod-plan.md` §4):
  - **Off (default):** legacy store, unchanged payload —
    `ChatSession.metadata_["history_compaction"]` =
    `{summary, covered_through_id, covered_count, version, updated_at}`
    (read/write now via the dedicated session above).
  - **On:** dedicated table `chat_history_checkpoints` (model
    `app/models/chat_history_checkpoint.py`, 1 row/session, PK
    `session_id` FK → `chat_sessions.id` ON DELETE CASCADE, summary check
    `char_length(summary) <= 16000`) written via get-then-add/update upsert
    (rollback + one get-then-update retry on failure). Reads are dual-read:
    table first (version/summary/covered-id validated) → on miss, legacy
    `metadata_` via the same dedicated session → on legacy hit, serve it and
    migrate-on-read into the table in that session (best-effort: a failed
    migrate rolls back only that session and still returns the payload).
    Writes go only to the table; `metadata_` is not written.
  `version` is `HISTORY_COMPACTION_PROMPT_VERSION` in both modes — bump it
  to invalidate.
- Migration A (additive: create table + `updated_at` index,
  revision `d5a9c2e7f401`, down_revision `c3e9a1b4d702`) and the idempotent
  backfill script `scripts/backfill_history_checkpoints.py` (`--dry-run`,
  batch 500) are implemented but **not yet run against the real DB** in this
  change. Migration B (scrubbing the legacy key from `metadata_`) and the
  phase-3 Redis read-through are still pending.
- Later compactions **fold in**: only messages newer than the stored
  covered-through id are summarized, on top of the previous checkpoint
  (DeepTutor-style fold-in). Fully-covered spans reuse the checkpoint with no
  call.
- Any failure (provider, timeout `HISTORY_COMPACTION_TIMEOUT_SECONDS`=30s,
  DB write failure, no recent messages) falls back to the deterministic
  extractive compaction — compaction must never break the request.
- Output cap `HISTORY_COMPACTION_MAX_OUTPUT_TOKENS` (1800); block cap
  `HISTORY_COMPACTION_MAX_CHARS` (8000), tail-keeping.
- **Overflow recovery** (`HISTORY_COMPACTION_OVERFLOW_RECOVERY_ENABLED`,
  default on): our token estimate can be lower than the provider's real
  window, so a turn can still be rejected as too long below the trigger.
  `is_context_overflow_error` (`app/core/llm/retry.py`) classifies such
  failures (INVALID_REQUEST family + provider phrasing — OpenAI "maximum
  context length"/`context_length_exceeded`, Anthropic "prompt is too
  long", Google "input token count exceeds…"), and the agent runner's
  `_run_scoped` force-compacts history once (newest pair verbatim, older
  span via the same LLM summarizer/extractive fallback) and retries the
  turn exactly once; a second overflow, or a block that is not smaller,
  surfaces the original error. The recovery checkpoint is emitted at
  settle with `reason: "overflow_recovery"`. Normal turns pay nothing —
  the rebuild only runs after a genuine overflow.
- **Manual `/compact`**: the `compact` slash command (available for
  `normal`/`chat`/`plan`, no citation suggestion; DTO `commands`/`command`
  accept it) forces compaction at prepare time regardless of the trigger
  (`force_compact` + `reason: "manual_compact"`), then the turn answers
  its question from the compacted history as usual. History holding only
  the newest pair logs `nothing_to_compact` and answers normally.
- **Checkpoint events on every path**: any turn that produces a compacted
  block — grounded or Thường, trigger/manual/overflow — emits exactly one
  `history.checkpoint` session event at settle with the full payload
  `{content, summary, covered_through_id, covered_count, version, reason}`
  (legacy payloads without `reason` read as `trigger`). The event-log
  projector replaces every message up to `covered_through_id` with the
  most-covering checkpoint and keeps later messages verbatim.

The synchronous `build_conversation_context` path is unchanged for non-stream
callers/tests; the async variant (`build_conversation_context_async`) is what
`prepare_stream` uses.

## 3. Follow-up classifier (`app/services/chat/followup.py`)

- No keyword heuristic (an earlier version had Vietnamese/English prefix and
  phrase lists as a pre-gate; removed to match the reference projects, where
  the model sees history as real messages and decides itself).
  `should_classify(content, history)` now depends only on history containing
  an assistant turn — every history-bearing turn is model-classified, the
  first turn never is. Accepted cost: one small classifier call (≤300 output
  tokens) per turn that already has history.
- `classify_followup`: builds a bounded recent transcript (newest-kept,
  `HISTORY_FOLLOWUP_MAX_HISTORY_CHARS`=12000), calls the gateway once
  (temp 0, ≤300 tokens, `HISTORY_FOLLOWUP_TIMEOUT_SECONDS`=15s) with
  `followup_classify_system.txt`, parses strict JSON
  `{mode, rewritten_query}`. Modes:
  - `meta` — about the conversation itself; answerable from history.
  - `rewrite` — factual but dependent; `rewritten_query` is a standalone
    question (rejected if empty or identical to the original).
  - `direct` — not dependent (also the fallback for every failure).
- Sub-flags: `HISTORY_FOLLOWUP_REWRITE_ENABLED` / `HISTORY_FOLLOWUP_META_ENABLED`
  downgrade their mode to `direct`; master `HISTORY_FOLLOWUP_ENABLED` off
  skips the gate entirely. All default `True`.
- Every decision is logged (`mode=` + `rewritten_query=`).

## 4. Meta bypass (`stream.py:_run_meta_answer`)

For `mode == "meta"`:

- No retrieval, no facet planning, no citation verifier, **no semantic cache**
  (lookup skipped and `query_hash=None`, so nothing is read or written).
- Generation uses `history_meta_system.txt` over a bounded newest-kept history
  transcript. Restating prior factual content keeps its original citation
  markers verbatim; nothing outside the conversation may be asserted.
- Answer is buffered, then persisted via the existing `outcome.mark_completed`
  path inside the normal try/finally (cancellation/budget cleanup intact) and
  streamed as `message.delta` + `message.done` with the same field shape as a
  direct-RAG completion (`execution_mode="history_meta"`, `citations=[]` —
  prior evidence records whose markers survive verbatim in the answer are
  persisted into message metadata via `_meta_prior_evidence`, preserving the
  marker→source mapping for later turns).
- Any generation failure falls through to the normal agent pipeline with the
  original directive (no partial deltas are emitted first).

`finalizer_history.txt` was rewritten to match: meta requests answer from the
Prior-conversation block (never from retrieved documents), prior markers are
kept verbatim and never renumbered/invented; factual follow-ups in the normal
pipeline still answer only from retrieved evidence.

## 5. Rewrite path

`rewrite` simply replaces the directive before cache hashing, so the facet
pipeline, retrieval, verifier and cache all operate on the standalone query.
Citation numbering therefore comes from the fresh retrieval, consistently
within that turn. Failure anywhere upstream degrades to the original
directive (today's behaviour).

## 6. Settings reference

| Setting | Default | Meaning |
|---|---|---|
| `HISTORY_FOLLOWUP_ENABLED` | `True` | Master switch for gate + classifier |
| `HISTORY_FOLLOWUP_REWRITE_ENABLED` | `True` | Allow rewrite mode (else downgrade to direct) |
| `HISTORY_FOLLOWUP_META_ENABLED` | `True` | Allow meta bypass (else downgrade to direct) |
| `HISTORY_FOLLOWUP_TIMEOUT_SECONDS` | `15.0` | Classifier call timeout |
| `HISTORY_FOLLOWUP_MAX_HISTORY_CHARS` | `12000` | Recent-transcript bound sent to classifier |
| `HISTORY_SCOPE_GATE_ENABLED` | `True` | Master switch for the Thường scope classifier call (project policy `off` still blocks; see Mode Thường below) |
| `HISTORY_SCOPE_TIMEOUT_SECONDS` | `10.0` | Scope classifier call timeout |
| `HISTORY_COMPACTION_LLM_ENABLED` | `True` | LLM checkpoint vs extractive-only compaction |
| `HISTORY_COMPACTION_MAX_CHARS` | `8000` | Compacted block cap (tail-keeping) |
| `HISTORY_COMPACTION_PROMPT_VERSION` | `"v1"` | DB checkpoint version; bump to invalidate after prompt edits |
| `HISTORY_COMPACTION_TIMEOUT_SECONDS` | `30.0` | Summarizer call timeout → extractive fallback |
| `HISTORY_COMPACTION_MAX_OUTPUT_TOKENS` | `1800` | Summary output cap |
| `HISTORY_COMPACTION_OVERFLOW_RECOVERY_ENABLED` | `True` | On provider context-overflow, force-compact history and retry the turn once; off restores legacy error behaviour |
| `HISTORY_CHECKPOINT_TABLE_ENABLED` | `False` | On: `chat_history_checkpoints` table with legacy dual-read/migrate-on-read; off: legacy `metadata_` slot (env-only, not runtime-config) |
| `HISTORY_SUMMARY_TRIGGER_TOKENS` | `12000` | Legacy ceiling for the trigger (effective trigger never exceeds it) |
| `HISTORY_BUDGET_RATIO` | `0.35` | Window-relative history budget ratio (DeepTutor-style) |
| `HISTORY_PLAN_MAX_TOKENS` | `14000` | Cap on the derived window budget before the legacy ceiling |
| `CHAT_HISTORY_MAX_CHARS` | `50000` | Existing verbatim budget (unchanged) |

The four follow-up/compaction toggles are also runtime-config keys
(`HISTORY_FOLLOWUP_*`, `HISTORY_COMPACTION_LLM_ENABLED`) so they can be flipped
without redeploy; env defaults are read from settings, keeping the two in sync.

Rollback: set `HISTORY_FOLLOWUP_ENABLED=false` (and/or
`HISTORY_COMPACTION_LLM_ENABLED=false`) — behaviour returns to the pre-change
pipeline; prompts and stored checkpoints become inert.

## 7. Tests

- `tests/test_history_followup.py` (18 tests): transcript turns 2/3 classify
  as `meta`; factual follow-up → `rewrite` with standalone query; standalone
  question with history → classifier returns `direct` (one call, directive
  unchanged); no assistant history → never classifies; parse/provider/
  timeout failures → `direct`; `compact_block` keeps newest lines;
  newest-pair guarantee; LLM compaction checkpoint-hit (no second call) and
  fold-in prompt contents; extractive fallback on provider failure; meta
  evidence filtering; `_run_meta_answer` uses history only and returns `None`
  on failure for pipeline fallback;
  `test_compaction_trigger_scales_with_model_window` (gpt-4o-mini → 12000,
  gpt-4 8192-window → 2867, legacy monkeypatch 50 still caps);
  `test_compaction_checkpoint_roundtrip_on_session_metadata` (DB roundtrip,
  unrelated metadata preserved, version mismatch → miss).
- Prompt pins in `tests/test_agent_prompts.py` updated for
  `finalizer_history.txt` and added for the three new prompts.
- Verified live on fresh sessions (2026-12-20 with the keyword gate,
  re-verified 2026-12-25 after removing it, model-decides): the original
  failing transcript now answers correctly — "tóm tắt lại tôi đã hỏi nhưng
  gì ạ" summarizes the three business-trip questions, "1 vài câu cụ thể
  được ko" restates the concrete figures (45 USD/ngày → 180 USD, 80%, thời
  hạn hoàn ứng) instead of abstaining, and a dependent factual follow-up
  ("vậy nếu đi 8 ngày…") rewrites, retrieves, and computes 360 USD.
  Backend logs for the re-test show exactly three classifications
  (`meta`, `meta`, `rewrite`) and none for the first turn.
  (One figure differs from the original incident transcript — 15 ngày vs
  7 ngày làm việc — because this session's retrieved passage states it
  differently; the mechanism, not the number, is what changed.)
- Re-verified live again on 2026-12-25 after the window-relative trigger +
  DB checkpoint change (fresh session, project "Test Doanh nghiệp & Thuế
  (compare)"): Q1 = 180 USD / 80% / 7 ngày làm việc; Q2 summary correct;
  Q3 now returns the concrete figures with markers kept verbatim (the meta
  prompt gained an explicit "when asked for specifics, give the figures
  themselves — do not merely re-list the questions" rule after one run only
  re-listed them); Q4 rewrote and computed 360 USD with a fresh citation.
  Logs again show `meta` / `meta` / `rewrite`, none on the first turn.
  Full targeted suite: 171 passed, 3 pre-existing failures (below).

Pre-existing failures unrelated to this change (present on HEAD, do not chase
here): `facet_plan_system.txt` prompt pin mismatch (×2 tests) and
`test_get_preferences_shape_and_gates` (modes payload gained `sac`).

## Known limitations

- Meta `message.done` carries `citations: []` in the public payload; prior
  markers remain in the text and their evidence records persist in message
  metadata, but source-panel payloads are not rebuilt for meta turns.
- Classifier usage in `prepare_stream` is not added to the per-task usage
  accumulator (it runs before the accumulator exists) — follow-up turns
  under-bill by ≤300 tokens.
- With `HISTORY_FOLLOWUP_META_ENABLED=false`, meta turns go through the normal
  pipeline (rewritten `finalizer_history.txt` still guides the finalizer, but
  retrieval happens).
- Meta cache exclusion is structural (`query_hash=None`, lookup skipped)
  rather than covered by a dedicated `prepare_stream`-level test.
- Compaction summarizer routing follows the gateway call pattern of the
  caller (no separate summarizer model config yet, unlike the harness
  per-model policies).
- Overflow recovery wraps the runner dispatch (`_run_scoped`); overflows
  swallowed inside the finalizer/facet pipeline (legacy refusal/fallback)
  and auxiliary calls (meta answer, direct-RAG fallback) are not retried,
  and the recovery compaction is in-memory only (not written to the
  checkpoint table — the next turn's preparer re-compacts from the DB).
- The checkpoint is a single latest slot per session (older covered-through
  generations are overwritten, not kept addressable). With
  `HISTORY_CHECKPOINT_TABLE_ENABLED` off (default) that slot is still the
  legacy `history_compaction` key on the session row's `metadata_` JSONB;
  the dedicated `chat_history_checkpoints` table (Migration A + backfill
  script implemented, not yet run on the real DB) takes over only when the
  flag is enabled. Migration B (scrubbing the legacy key) and phase-3 Redis
  read-through are not done yet.

## Comparison with the reference projects

| Aspect | DeepSeek Harness | DeepTutor | This project (after the change) |
|---|---|---|---|
| Follow-up handling | No classifier: full session log is projected as messages; the model itself decides (answer vs tool) inside the agent loop | No classifier: `UnifiedContext.conversation_history` enters one loop conversation as real messages; the model decides tool use itself | One small classifier LLM call per history-bearing turn decides `meta` / `rewrite` / `direct`; first turn never classified |
| Keyword heuristics | None (no intent lists anywhere) | None in the chat loop; the research capability's rephrasing stage is an LLM conversation, not regex lists | **Removed** — an earlier keyword pre-gate was deleted to match the references; the gate is now only "has an assistant turn" |
| Query rewriting | Implicit: the model writes tool queries with history in context | Implicit in chat; explicit rephrasing stage only in `deep_research` | Explicit: classifier returns a standalone `rewritten_query` for dependent factual follow-ups, then the existing facet pipeline runs unchanged |
| History source of truth | Durable session log (server) | Session store (server), assembled per turn by `ContextBuilder` | DB branch by `parent_id` (server, `preparer._load_branch_history`) |
| Compaction trigger | Token pressure: 80% of the routed model's window (minus output/headroom) | Token budget ratios (history ≤35% of window, capped) | Window-derived: `min(max(256, window×0.35), 14000)` capped at the legacy 12000 ceiling — DeepTutor-style ratios, behaviour identical for today's 128k default model |
| Compaction method | LLM structured checkpoint (8 sections, verbatim intent), replaces oldest balanced span, newest 16% verbatim | LLM summarizer (`_ContextSummaryAgent`), stored summary with fold-in/rebuild, newest turn always retained | LLM structured checkpoint (5 sections, figures+markers verbatim), DB-persisted on the session row with fold-in, newest pair always verbatim, extractive fallback |
| Meta questions ("what did I ask?") | Answered by the model from the projected log/checkpoint | Answered by the model from history messages in the loop | Dedicated `meta` mode answered from history transcript; no retrieval/verifier/cache |
| Extra cost per turn | None (no separate classification call) | None for chat (rephrasing only in `deep_research`) | ≤300-token classifier call on turns that already have history; first turn free |

Net: the reference loops get follow-up handling "for free" because history is
first-class context for a free-running model. This project keeps its
facet + citation-verifier pipeline (the product's citation guarantee), so it
needs the explicit classification seam the references do not have — but the
seam itself is now model-decided, with no keyword lists.

Rough alignment for the history/compaction subsystem only (not the whole
loop): ~85% with DeepTutor (server-side assembly, window-ratio budget,
stored summary with fold-in) and ~70% with the Harness (structured
checkpoint shape, pressure-driven trigger replaced by the capped
window-ratio budget above, no free-running loop). Numbers are estimates to
guide future work, not measurements.

## Mode Thường (`chat`, free loop)

Bên cạnh đường grounded ở trên, lượt được chọn mode `chat` ("Thường")
chạy `FREE_LOOP` trong `AgentLoopRunner` (xem
`docs/normal-free-loop-pattern.md` §3/§6). Khác mode Tài liệu
(`normal`): không classifier meta/rewrite, không semantic cache, không
facet pipeline/citation verifier — lịch sử vào prompt dưới dạng
messages thật (system + `conversation_history` đã chiếu + tin hiện
tại, vẫn qua `_load_branch_history`/compaction như cũ) nên câu nối
tiếp/meta do model tự xử lý; round không gọi tool = finish, tool là
tùy chọn theo mount policy đóng băng đầu lượt. Phần projector riêng
của mode này: assistant message có `tool_records` trong `metadata_`
(preparer đính kèm vào `conversation_history`) được tái dựng thành cặp
`assistant{tool_calls}` + `role=tool` ngay sau đó khi route hỗ trợ
native tools, và bị bỏ qua (chỉ giữ text) khi route không hỗ trợ.
Mode Tài liệu không dùng projector này và giữ nguyên classifier +
facet pipeline như mô tả ở các mục trên.

Production hardening của mode Thường (xem
`docs/normal-free-loop-pattern.md` §6): ở native route, text từng round
được stream `message.delta` theo chunk ngay khi model phát (route
JSON-action vẫn buffer như cũ); `result_summary` được lưu tới 4000 ký
tự; preparer chèn thêm đúng một entry `_interrupted` của assistant
FAILED gần nhất vào `history_context` (cờ
`include_interrupted_assistant_anchor`, chỉ stream bật cho mode `chat`
— `_load_branch_history` và provider `messages` vẫn COMPLETED-only nên
đường grounded không đổi); thứ tự wire-name ToolStep đóng băng được
lưu kèm assistant message dưới dạng `tool_order` và lượt chat sau sắp
xếp lại schemas theo thứ tự đó sau khi lọc policy (policy loại thắng
thứ tự). Khối compacted không được chuyển thành trailing snapshot:
trong `history_context` nó không tồn tại dưới dạng một entry tóm tắt
riêng mà là các entry excerpt theo thứ tự thời gian, nên giữ nguyên
chronology như hiện tại.

Scope gate (mode Thường only): vì free loop không có facet planner giữ
đúng chủ đề, `prepare_stream` áp policy theo project
(`projects.settings["chat_mode_policy"]` = `off|doc_creative|research|open`,
thiếu/sai → `doc_creative`) trước vòng lặp. Policy ≠ `open` (và gate
`HISTORY_SCOPE_GATE_ENABLED` bật) chạy một lần phân loại nhỏ qua gateway
(`app/services/chat/scope_gate.py`, prompt `scope_classify_system.txt`,
temp 0, ≤200 tokens, `HISTORY_SCOPE_TIMEOUT_SECONDS`=10s) với output
strict JSON `{"scope": "in|out|meta"}`: `meta` (hỏi về chính hội thoại)
luôn qua; `in` gồm tài liệu/chủ đề project kể cả sáng tạo trên tài liệu
(và nghiên cứu web liên quan khi `research`); `out` bị chặn. Lỗi
classifier: fail-closed với platform key, fail-open với BYOK
(`effective_key_id`). `off` chặn mọi lượt chat không gọi classifier;
`open` bỏ qua gate. Lượt bị chặn dùng `followup_mode="scope_blocked"`
(+`scope_block_reason`): stream trả refusal cố định không gọi LLM,
`execution_mode="scope_refusal"`, `citations=[]`, persist như turn hoàn
thành (không retrieval/semantic cache). Lớp hai trong free loop: lọc
ToolStep theo policy (bỏ `sandbox.exec`; `doc_creative` bỏ thêm
`web.search`/`web.fetch`, `research` bỏ `web.fetch`) + system message
phạm vi khi policy ≠ `open`.

Session event log v1 (shadow, append-only — chi tiết
`docs/normal-free-loop-pattern.md` §6): mọi lượt chat settle qua
`ChatStreamOutcomeHandler._update_outcome` đều ghi thêm một chuỗi event
có thứ tự vào bảng `session_events` (seq cấp trong transaction của
outcome bằng advisory lock theo session trên PostgreSQL, payload cắt
chuỗi >8000 ký tự) — `turn.started`/`message.user` ở đầu, phần giữa do
free loop thu thập theo thời gian thực (`loop.*`, `tool.call`/
`tool.result`), `message.assistant`/`turn.finished` ở cuối; lượt bị
scope-blocked ghi thêm `scope.decision`. Ghi log chạy trong savepoint
của transaction outcome nên lỗi log không bao giờ làm hỏng lượt chat đã
settle. Log hiện **chỉ ghi + tra cứu**
(`GET /api/v1/chat-sessions/{id}/events`), projector lịch sử vẫn đọc từ
`chat_messages` như cũ — thay nguồn projector là bước sau; lượt trúng
semantic cache chưa được ghi vào log ở v1.

## References

- Harness: `packages/compaction/compaction-basic/README.md` (trigger 0.8,
  retain newest 16% verbatim, structured `<compacted-summary>` checkpoint
  with verbatim intent).
- DeepTutor: `deeptutor/services/session/context_builder.py` (stored summary,
  fold-in, newest turn always retained), `deeptutor/agents/loop/pipeline.py`
  (`_build_loop_messages`: one conversation, history as real messages).
- Incident: follow-up turns "tóm tắt lại tôi đã hỏi nhưng gì ạ" and
  "1 vài câu cụ thể được ko" in a business-trip RAG session (2026-12-20).
