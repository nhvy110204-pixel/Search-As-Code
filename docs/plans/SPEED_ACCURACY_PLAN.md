# Plan Tăng tốc + Độ chính xác — học từ DeepTutor × deepseek-harness (đối chứng 2026-12-15)

> Nguồn: bộ câu pilot q1/q2b/q3 chạy cùng model `gpt-4o-mini`, cùng hai tài liệu trên cả ba dự án
> (xem `docs/comparison_3projects_2026-12-15.md`): RAGFlash 19,9s/câu (đúng nội dung 16/17 facet,
> sai 1 lỗi chọn khoảng thâm niên ở q1), DeepTutor 10s/câu (một lần retrieve tiền nạp, `tool_steps=0`,
> sai phân bổ lương ở q2b dù bằng chứng đầy đủ trong log), harness 22,3s/câu (đọc trọn file, đúng nội dung
> 17/17 nhưng tốn 20–27K tokens/câu).
>
> Số đo audit hiện tại của RAGFlash (400 lần gọi gần nhất): `facet.plan` TB 3.388ms chạy tuần tự,
> `memory.recall_context` TB 2.249ms tuần tự ở planner, `answer.compose_facet` 2.800ms,
> `citation.verify_facet` 1.147ms; trường token trong `agent_tool_calls` của các tool LLM đều bằng 0
> (chưa ghi usage) nên chưa tối ưu chi phí/token được.

## Nguyên tắc

- Mọi thay đổi nằm sau cờ mặc định an toàn hoặc thuần nội bộ không đổi hành vi khi không kích hoạt.
- Không phá hợp đồng SSE; golden SSE phải pass sau mỗi lát.
- Đo trước tối ưu sau: lát đo token đi trước để các lát tốc độ có thước đo.
- Bài học âm từ harness (đọc lại file mỗi lượt, tiêm skill-catalog 5,9K ký tự mỗi request) không áp dụng.

## Lát A (P0) — Ghi usage/token vào audit của tool LLM

Mục tiêu: `agent_tool_calls.input_tokens/output_tokens` phản ánh thật cho `facet.plan`,
`answer.compose_facet`, `citation.verify_facet`; có thêm `cached_tokens` (cache-read) để đo hiệu quả
prompt caching kiểu DeepTutor (77–78%) / harness (`cacheRead 8320/11910`).

Hiện trạng: `LLMResult.usage` đã chuẩn hoá (`input_tokens`, `output_tokens`, `cached_tokens`) trong
`app/core/llm/types.py`; `ToolCallAuditService.settle(..., input_tokens, output_tokens)` đã nhận;
`ToolResult` chưa mang usage và các handler catalog đang bỏ rơi kết quả gateway.

Việc:

1. `ToolResult` (contract.py): thêm `input_tokens: int = 0`, `output_tokens: int = 0`,
   `cached_tokens: int = 0` (mặc định 0 để tương thích ngược mọi handler hiện có).
2. Registry settle: truyền ba trường trên xuống audit writer; writer ghi thêm cột/field
   `cached_tokens` nếu bảng đã có đường sẵn — kiểm tra model `agent_tool_calls` trước: nếu chưa có cột
   thì **không** thêm migration trong lát này, thay vào đó cộng cached vào… không: phương án đúng là
   thêm cột kèm migration `down_revision` của migration hiện tại và test upgrade/downgrade như các
   migration trước. Quyết định theo hiện trạng bảng khi đọc code, ghi rõ trong báo cáo.
3. Handler `facet.plan` / `answer.compose_facet` / `citation.verify_facet`: trích usage từ kết quả
   gateway (complete/stream) vào `ToolResult` của lượt gọi. Chỉ các đường đã dùng gateway thật;
   fake gateway trong test không có usage thì giữ 0.
4. Test: handler giả trả usage → audit row có số đúng; handler không usage → 0 như cũ (regression).

Ranh giới file: `contract.py`, `registry.py`, `tool_call_audit.py`, model+migration (nếu cần),
`tools/catalog/plan.py`, `tools/catalog/compose.py`, `tools/catalog/verify.py`, test mới.

## Lát B (P0) — Kiểm tra nhất quán theo khoảng + kiểm tra trên toàn văn lắp ráp

Mục tiêu: bắt lỗi q1 quan sát thật — draft nêu "7 năm" nhưng áp khoảng "từ đủ 3 năm đến dưới 5 năm"
→ 16 ngày. `numeric_consistency` hiện chỉ kiểm tổng phân bổ ngày lương trong từng draft facet.

Việc:

1. Mở rộng `numeric_consistency.py` — kiểm tra khoảng: trích các mệnh đề dạng
   "từ đủ X năm đến dưới Y năm" / "X đến Y năm" kèm giá trị suy ra nêu trong cùng draft
   (số năm thâm niên tường minh, hoặc suy từ hai mốc năm tường minh trong draft),
   và giá trị ngày/số được gán cho khoảng đó. Vi phạm nếu giá trị suy ra nằm ngoài [X, Y).
   Chỉ báo khi cả ba yếu tố (khoảng, giá trị suy ra, giá trị được gán) đều tường minh trong draft —
   tránh báo giả; ghi rõ các dạng cố ý không bắt (số bằng chữ, khoảng không nêu).
2. Kiểm tra trên **toàn văn đã lắp ráp** trong facet pipeline: sau khi lắp segments, chạy cả
   kiểm tra tổng phân bổ lẫn kiểm tra khoảng trên assembled text (điểm mù đã biết từ đợt facet
   grouping: model không điền group thì mỗi draft chỉ có một hạng mục). Vi phạm → sửa lại đúng
   facet chứa mệnh đề vi phạm **một lần** với feedback cụ thể (khuôn repair sẵn có), vẫn vi phạm
   thì giữ nguyên văn + `numeric_consistency_warnings` như hiện tại.
3. Verifier prompt (`citation_verifier_system.txt`): thêm một luật ngắn kiểu luật hạng-lương hiện
   có — claim gắn giá trị vào sai khoảng/khoảng thâm niên bị coi là unsupported dù số có trong excerpt.
   Cập nhật ghim sha256 + chuỗi khóa trong `tests/test_agent_prompts.py` nếu chạm prompt.
4. Test phủ: draft sai của q1 (7 năm + khoảng 3–<5 + 16 ngày) bị bắt; draft đúng (7 năm + khoảng
   5–<10 + 18 ngày) không bị bắt; assembled hai segment tự mâu thuẫn bị bắt dù từng draft riêng lẻ đạt;
   regression các test numeric/facet hiện có.

Ranh giới file: `tools/numeric_consistency.py`, `tools/facet_pipeline.py`,
`prompts/citation_verifier_system.txt`, phần ghim trong `tests/test_agent_prompts.py`, test mới.
Không chạm `planner.py`, `loop.py`, `tool_calling.py`, catalog handler.

## Lát C (P1) — Tốc độ: song song hoá tiền xử lý + tách facet xác định

Mục tiêu: cắt ~3–5 giây/câu khỏi chuỗi tuần tự mà không đổi ngữ nghĩa.

Hiện trạng: planner chạy `memory.recall_context` một mình; `facet.plan` chạy muộn trong
`facet_pipeline.run()` khi synthesis bắt đầu (tracker trống) — hai việc chỉ phụ thuộc directive
nên độc lập nhau.

Việc:

1. **Chia facet xác định bằng code thuần** (module mới `tools/facet_split.py`): tách directive theo
   các nhãn tường minh `(1) (2) (3)`, `1. 2. 3.`, `(a) (b)` khi xuất hiện ≥2 phần độc lập, giữ nguyên
   thứ tự; không có nhãn thì trả rỗng (đi đường LLM cũ). Thuần regex/đánh dấu, có test cho các dạng
   đã gặp trong bộ câu chuẩn và dạng không có nhãn.
2. **Planner chạy song song**: khi facet pipeline bật, planner thực thi batch
   `memory.recall_context` + facet-seeding qua `registry.execute_batch` (bộ lập lịch §3.5 sẵn có):
   facet-seeding dùng kết quả của (1) nếu có, ngược lại gọi `facet.plan` — đồng thời với recall.
   Kết quả facets/facet_groups được trả vào state để `resolve_facet_tracker` dùng, pipeline bỏ qua
   lời gọi `facet.plan` của chính nó. Giữ nguyên đường fallback direct-recall hiện có khi tool lỗi.
   `facet.plan` vẫn chạy tuần tự như cũ khi cờ facet pipeline tắt (không đổi hành vi).
3. Test: planner giả lập — hai tool chạy trong một batch (điểm kiểm: thứ tự audit/batch_id),
   directive có nhãn (1)(2) → không gọi `facet.plan` LLM mà facets vẫn đúng thứ tự;
   directive không nhãn → vẫn gọi `facet.plan`; tắt cờ → hành vi cũ nguyên vẹn.

Ranh giới file: `steps/planner.py`, tạo mới `tools/facet_split.py`, test mới.
Không chạm `facet_pipeline.py` (trừ khi điểm nối bắt buộc thừa nhận facets đã seed — kiểm tra trước,
`resolve_facet_tracker` đã đọc `state["facets"]`), không chạm loop/tool_calling/catalog.

## Lát D (P1, đợt 2 sau B) — Kho nhỏ đọc hết (exhaustive evidence)

Mục tiêu: học trần trên của harness (đọc trọn file → không sót điều khoản) trong giới hạn chi phí.

Việc:

1. Trong facet pipeline, khi tổng số chunk của project (lấy từ `document.list` qua registry,
   trường đếm sẵn có) ≤ ngưỡng cấu hình mới `FACET_EXHAUSTIVE_MAX_CHUNKS` (mặc định tắt bằng
   ngưỡng 0 cho đến khi canary), nạp toàn bộ chunk làm `evidence_hits` thay cho top-k của lần
   truy xuất đầu — vẫn đi qua `_dedupe_hits` + `_prepare_and_validate` như cũ.
2. Trần token: chỉ exhaustive khi tổng ký tự ước lượng ≤ `FACET_EXHAUSTIVE_MAX_CHARS`;
   vượt ngưỡng thì hành vi cũ nguyên vẹn. Log/audit ghi rõ đường exhaustive đã dùng.
3. Test: project giả ≤ ngưỡng → compose nhận đủ chunk của cả hai tài liệu kể cả chunk không
   khớp query; vượt ngưỡng → hành vi cũ; cờ 0 → không đổi hành vi.

Ranh giới file: `tools/facet_pipeline.py`, `config/settings.py` (đợt 2), test mới.
Làm **sau** lát B để tránh xung đột file.

## Lát E (P2, đợt 2 song song với D) — Loop native đa lượt + fast-path một facet

Mục tiêu: hoàn thiện phần còn thiếu đã ghi nhận ở P0 — loop tiếp tục khi có `_tool_results`
thay vì dừng ở `_pending_code=None`, replay cặp tool-call/tool-result vào lời gọi kế,
và fast-path bỏ qua vòng reasoner khi pipeline tự đủ điều kiện.

Việc:

1. `runtime/loop.py`: sau lượt reasoner, nếu update mang `_tool_results` (và chưa chạm trần lượt/
   ngân sách) thì tiếp tục vòng lặp reasoner thay vì break; vẫn dừng ở `done` không có action
   như hiện tại. Các bước executor/validator (đường sandbox) không chạy ở nhánh này.
2. `tool_calling.py`: khi dựng messages cho lượt kế, chèn các `AIMessage` mang tool-calls và
   `ToolMessage` đã có trong state giữa system và Human instruction hiện tại, để adapter gửi
   đúng cặp lên provider (adapter đã sẵn sàng từ P0). Giữ fallback JSON-action nguyên vẹn;
   bỏ instruction đổ schemas khi native khả dụng (đã xong ở P0) giữ nguyên.
3. **Fast-path**: cờ mới `AGENT_FAST_PATH_ENABLED` (mặc định False). Khi bật + facet pipeline bật
   + tracker đã có facets (từ planner/lát C) → bỏ qua vòng reasoner, vào thẳng synthesis;
   pipeline tự truy xuất bổ sung cho facet thiếu (đường suppplement sẵn có). Tắt cờ → hành vi cũ.
4. Test: fake gateway hai lượt (lượt 1 phát native call, lượt 2 phát done) → loop chạy đủ hai lượt,
   lượt 2 nhận đúng cặp tool-call/tool-result; fast-path bật → không có lượt reasoner nào,
   đáp án vẫn đủ facet; tắt cờ → nguyên vẹn.

Ranh giới file: `runtime/loop.py`, `tools/tool_calling.py`, `config/settings.py`, test mới/cập nhật.
Làm **sau** lát C (cùng chạm vùng điều phối lượt) và song song được với D.

## Nghiệm thu chung

- Toàn bộ suite liên quan pass: agent prompts, facet grouping, native loop, golden SSE,
  llm adapters/gateway, tool capability, eval grader, react nodes + các test mới của từng lát.
- Chạy sống: restart API (cả hai cờ bật), bộ eval 3 câu pilot qua browser (q1 phải đạt 18 ngày),
  và đo lại bảng thời gian trước/sau từ audit (đặc biệt `facet.plan` không còn trên đường nóng
  khi directive có nhãn tường minh).
- Cập nhật trạng thái trong tài liệu này + `AGENT_TOOLS_PROD_PLAN.md` khi các lát land.

## Trạng thái triển khai (2026-12-15, đợt 1 + đợt 2 đã land trong working tree, chưa commit)

- **Lát A xong**: `ToolResult` mang `input/output/cached_tokens`; migration `a1c9e7f3b502` thêm cột
  `cached_tokens` (đã apply DB dev, upgrade/downgrade sạch); `facet.plan`/`compose`/`verify` ghi usage thật.
  Chưa đo: planner/finalizer/reasoner không qua registry; lượt timeout/lỗi.
- **Lát B xong**: band checker (gồm dạng khoảng bằng số thứ tự chữ sau khi bắt lỗi sống lần hai),
  kiểm tra trên toàn văn assembled + repair một lần đúng facet, luật khoảng trong verifier prompt.
- **Lát C xong**: planner chạy batch recall + facet-seeding; `facet_split` tách xác định cho directive
  có nhãn tường minh. Lưu ý: `facet.plan` là barrier nên câu không nhãn chưa tiết kiệm wall-clock.
- **Lát D xong**: exhaustive có ngưỡng (mặc định 0 = tắt), tôn trọng phân trang/trần ký tự/ngân sách;
  `document.read` đã được làm giàu metadata định danh để hits qua được `prepare_evidence`.
- **Lát E xong**: loop native tiếp tục đa lượt khi có `_tool_results` (chống stale bằng identity snapshot),
  replay cặp tool-call/tool-result (dựng lại nửa assistant cho ToolMessage native-marked),
  cờ `AGENT_FAST_PATH_ENABLED=False` bỏ qua vòng reasoner khi facets đã seed.
- Kiểm chứng: toàn bộ suite liên quan **236 passed** (đợt 1) + **119 passed** (đợt 2).
- Sống sau đợt 1+2: q1 đúng (18 ngày, khoảng 5–<10) ở hai lượt liên tiếp; q2b đúng ở lượt chạy lại
  nhưng một lượt sai ("8 ngày nguyên lương") lọt qua vì chỉ nêu một hạng mục có số — checker tổng
  phân bổ cố ý im lặng ở trường hợp <2 hạng mục có số, và verifier vẫn phán supported. Điểm này là
  việc chính xác còn lại: cân nhắc checker suy luận tổng từ tiền đề câu hỏi (đã dùng X + thêm Y,
  trần trong bằng chứng) hoặc siết luật số học phái sinh trong verifier. q3 một lượt sai hạn chót
  (đếm Thứ Sáu là ngày 1) và thiếu định nghĩa Quy chế — phương sai của model, theo dõi qua các lượt eval.
- Thời gian sống dao động mạnh theo provider (17–50s/câu trong các lượt tối 2026-12-15, tokens/s
  xuống 3–5), chưa kết luận được mức tiết kiệm của fast-path/song song hoá từ mẫu đơn lẻ;
  cần chạy bộ eval nhiều lượt và đọc `duration_ms`/token từ audit để kết luận.

### Tổng hợp token toàn trình (2026-12-16)

- **Collector theo contextvar** (`app/core/llm/usage_tracking.py`): gateway ghi usage của mọi lời gọi
  `complete`/`stream` thành công (và một phần khi lỗi sau khi đã phát nội dung) + adapter ghi embedding;
  loop gắn nhãn node theo step (`planner`, `reasoner`, `synthesis.facets`, `memory.extraction`...),
  registry gắn nhãn `tool:<name>` kể cả cho embedding bên trong handler (delta attribution cho
  audit khi handler không tự báo usage, không áp dụng cho batch song song).
- **Ledger bền** `llm_usage_calls` (migration `b2d8f4a6c501`, head hiện tại): một dòng cho mỗi lời gọi
  gồm node/provider/model/input/output/cached/duration + run/session/user/project; ghi fail-safe ở
  cuối mỗi lượt stream (kể cả đường fallback — collector mở ở `_pump_events`). Provider không báo
  usage hoặc adapter giả thì không ghi dòng 0.
- **Hiển thị**: `message.done` mang `prompt_tokens` (input thật), `completion_tokens`, `total_tokens`,
  `cached_tokens`, `cache_hit_rate`, `token_usage_by_node`; DB message lưu prompt/completion thật;
  footer UI hiện tổng tokens + cache% khi có. Snapshot vàng SSE đã cập nhật thêm các khóa mới.
- Kiểm chứng sống QL1: ledger có 6 dòng cho lượt (compose 2.885 vào/308 ra, verify 1.183/77,
  embedding recall 156) và money checker đã bắt draft sai gốc lương trong chính lượt đó rồi sửa đúng.
- Chưa đo: lời gọi LLM ngoài gateway (consolidator nền Celery chạy không có collector) và token của
  lượt bị timeout trước khi provider báo usage.

### Bổ sung đợt hoàn thiện (sau test sống vòng 1) + đo lại

- **Checker tiền đề phân bổ** (`build_expected_split`/`check_allocation_vs_expected`): suy phân bổ kỳ vọng
  từ số ngày đã dùng trong directive + tổng thêm + trần trong bằng chứng, bắt cả draft chỉ nêu một
  hạng mục ("8 ngày nguyên lương; không có ngày nào hưởng 70%"). Nối vào cả tầng facet lẫn toàn văn.
- **Đa dạng tài liệu trong `_supporting_records`**: facet nhắc nhiều tài liệu ("cả hai tài liệu"...)
  được bổ sung record tốt nhất từ tài liệu còn thiếu (sửa ca q3 thiếu định nghĩa Quy chế một lượt).
- **`document.read` làm giàu metadata định danh** trong `sources` để hits exhaustive qua được
  `prepare_evidence` (trước đây bị loại từng hit).
- **Eval runner gắn `llm_key_id`** (`EVAL_LLM_KEY_ID`): nguyên nhân gốc của các lượt eval fail toàn bộ
  trước đây là runner không gửi key nên backend chọn BYOK mới nhất của tài khoản (Google, 503) thay
  vì key OpenAI mà browser gắn vào phiên.
- **Đo lại bằng eval API (cùng 3 câu, khóa BYOK OpenAI `gpt-4o-mini` như browser):**
  fast-path tắt: q1 35,1s (5/5), q2b 25,6s (8/8), q3 35,9s (6/7 — chỉ trượt facet mẫu câu "ngày thứ 1",
  nội dung đúng trọn) → TB 32,2s, 19/20 facet.
  Fast-path bật (`AGENT_FAST_PATH_ENABLED=true` ở tiến trình): q1 12,6s (5/5), q2b 10,5s (8/8),
  q3 13,9s (6/7 như trên) → TB 12,3s, 19/20 facet. Tức fast-path cắt khoảng 60% thời gian trong cặp
  lượt này với độ chính xác không đổi (cảnh báo: phương sai provider giữa các lượt vẫn lớn,
  cần thêm lượt để lấy trung vị trước khi bật mặc định).
- So với lượt đối chứng ban đầu (browser, trước mọi lát): 19,9s/câu TB, đúng nội dung 16/17 facet
  nội dung (sai q1 số ngày phép). Sau các lát: đúng nội dung 17/17 ở lượt eval gần nhất.

### Đợt tài liệu Lương/KPI (2026-12-15 tối)

- Hai fixture mới `salary_policy.pdf` + `kpi_policy.pdf` (sinh bằng PyMuPDF từ văn bản có chủ đích:
  định nghĩa "ngày công chuẩn" mâu thuẫn, bảng lương theo ngạch, hệ số thâm niên 10%, thưởng KPI
  theo xếp loại, trừ điểm đi muộn). Đã nạp vào cả ba dự án (RAGFlash project, DeepTutor KB
  `compare-kb` thành 4 tài liệu, harness đọc bản `.txt` trong `compare_corpus/`).
- Kết quả QL1/QL2/QL3: DeepTutor và harness đúng nội dung trọn ở cả ba câu (11/11 facet);
  RAGFlash đúng QL2/QL3, QL1 sai kiểu **facet phái sinh-phụ-thuộc** (facet tổng thu nhập không có
  kết quả của hai facet trước; facet tiền thưởng chỉ nêu 150% không nhân ra số tiền).
- Đã sửa: planner gán cùng `group_id` cho các facet khi một facet sau hỏi tổng suy từ các facet
  trước (`facet_groups_for_split`, gồm dạng số thứ tự); prompt facet.plan thêm luật (8) derived-total
  cùng nhóm; compose discipline thêm mẫu câu tiền tệ phái sinh; thêm **money-premise checker**
  (bảng lương theo ngạch + hệ số thâm niên + % thưởng KPI suy từ văn bản, bắt draft dùng sai gốc
  lương) nối vào cả tầng facet lẫn toàn văn như allocation checker.
- Test sống lại QL1 (tắt semantic cache ở tiến trình để tránh replay): đúng trọn 22tr/33tr/55tr với
  phép tính tường minh, 11,4s. QL2/QL3 không đổi.
- **Giao diện hiển thị kiểu hai mẫu (2026-12-16)**: timeline bước xử lý theo từng tool
  (gom các đoạn truy xuất liên tiếp thành một hàng "Truy xuất bằng chứng · N đoạn", nhãn thân thiện
  cho sinh mã/thực thi sandbox, chi tiết mở khi bấm), footer "✓ Hoàn thành trong Xs · tokens",
  và đáp án dùng heading markdown theo từng phần + số liệu đậm. Kèm theo, bộ lọc uncited của verifier
  miễn trừ dòng heading/nhãn đậm thuần cấu trúc và dòng phương trình thuần số học, và chấp nhận
  citation ở cuối đoạn (trước đây các heading mới khiến draft bị phán unsupported hàng loạt —
  đã kiểm chứng sống QL1 đúng trọn 22/33/55 triệu với heading hiển thị đúng).
- **Lưu ý vận hành**: semantic cache hiện không có phiên bản hoá theo thay đổi checker/prompt —
  đáp án sai nhưng được verifier phán supported vẫn bị cache và replay nguyên văn ở các lượt sau
  (đã quan sát trực tiếp: QL1 cũ trả lại trong 0,3s). Nên gắn phiên bản checker/prompt vào khóa cache
  hoặc vô hiệu cache khi đổi luật kiểm tra; tiến trình test hiện tắt cache bằng env.

## Lát F — Citation theo lệnh `/cite` (mặc định thường không kiểm chứng)

> Thuật ngữ: `/cite` là **command + cờ theo lượt/phiên** trong mode Normal hiện có,
> không phải một Mode theo §3.6 (ModeDefinition có luồng/stage riêng + snapshot đăng ký trong
> ModeRegistry). Mode thật (Plan/Research...) là việc tương lai; lát này chỉ đổi một stage
> kiểm chứng trong cùng luồng Normal.

Thiết kế theo hai mẫu: DeepTutor đưa năng lực thành capability/mode gọi tường minh
(Mode: Explain/Solve/Plan/Research), harness đưa lệnh slash (`/plan`, `/goal`...) vào composer.
Chat thường giữ citation marker + panel nguồn (rẻ, vẫn truy vết được) và các checker số học
thuần code (gần như miễn phí), nhưng **bỏ vòng verify LLM + sửa lại**; lệnh `/cite` (hoặc toggle
trên composer) bật lại toàn bộ vòng kiểm chứng + retry cho lượt/phiên đó.

- Hợp đồng: `ChatStreamRequest.citation_mode: "off" | "verified" | null`; null → mặc định qua
  settings `CITATION_MODE_DEFAULT` (mặc định `"off"`). FE luôn gửi trường này (mặc định `"off"`,
  `/cite` ở đầu tin nhắn là one-shot "verified" cho lượt đó, toggle là trạng thái phiên phía client).
- Chế độ off: facet pipeline bỏ qua `citation.verify_facet` (verdict coi như supported khi draft
  không rỗng để các checker xác định vẫn chạy và sửa đúng một lần khi vi phạm); legacy finalizer
  bỏ bước `citation_validator`. Orphan-citation suppression và `_prepare_and_validate` (DB) giữ nguyên.
- Semantic cache chỉ lưu ở chế độ verified (điều kiện sẵn có theo overall status cần thêm chốt chặn này).
- Tiết kiệm kỳ vọng: bỏ ~1,1 giây/facet verify tuần tự + các lượt sửa lại do verifier gây ra
  (đo bằng audit trước/sau).
- **Đã triển khai (2026-12-16)**: backend (DTO field + resolve qua settings mặc định `off`, pipeline/legacy gate, cache chỉ lưu khi verified) và frontend (`/cite` trong popup = toggle dính phiên kèm chip tắt, gõ `/cite` đầu tin nhắn = one-shot một lượt, luôn gửi `citation_mode` cấu trúc — backend không parse văn bản). Khuôn mẫu áp dụng: mode dính theo phiên + reference một lượt của DeepTutor; lệnh là registry entry có handler + chip mode trên composer của harness.
- **Đo sống cùng câu QL1**: thường (off) 15,4s · 6.317 tokens, 0 lời gọi verify trong audit; `/cite` (verified) 27,8s · 8.707 tokens, 2 lời gọi verify — đúng đáp án 22/33/55 triệu ở cả hai chế độ, verified tốn thêm ~45% thời gian và ~38% token.

## Lát G — Command registry + trạng thái beta cho lệnh/mode chưa có

Bài học từ hai mẫu: lệnh/mode là registry entry có handler thật (DeepTutor capability
manifest, harness plugin command), không phải nhãn tĩnh phía client. Hướng chuẩn hoá:

- **Backend là nguồn sự thật**: `app/services/agent/commands.py` khai báo từng lệnh
  {id, nhãn, mô tả, template chỉ thị, gợi ý citation_mode, cờ exhaustive}; endpoint
  `GET /api/v1/chat/commands` trả danh sách dùng được + danh sách chưa có (`available=false`).
- **Request theo lượt**: thêm trường cấu trúc `command` (explain/compare/find/table);
  `/cite` giữ đường riêng qua `citation_mode` như lát F. Resolve mặc định:
  trường tường minh của lượt > gợi ý của lệnh > settings default.
- **Frontend**: menu lệnh hiển thị cả lệnh chưa có nhưng khóa (disabled) kèm tooltip
  "Beta — chưa có lệnh này"; option mode chưa có (Plan/Deep Research) trong dropdown
  mode cũng disabled kèm tooltip "Beta — chưa có mode này" thay vì chọn được rồi không có tác dụng.
- Lệnh mới đợt này: `/explain`, `/compare`, `/find` (exhaustive khi khớp ngưỡng), `/table` —
  đều là template chỉ thị bơm vào compose/finalizer qua tham số tường minh, không parse văn bản.

## Lát H — Settings tabs: Tools / Commands / Modes (điều khiển thật, MCP khóa beta)

Tab Tools hiện tại chỉ là bề mặt trang trí phía client (toggle cục bộ, MCP bịa).
Ngược lại theo khuôn hai mẫu — DeepTutor: `/settings/tools` bật/tắt tool người dùng được dùng
và readiness matrix khóa theo điều kiện sẵn sàng; harness: settings của plugin là nguồn sự thật
thực thi ở backend — lát này biến ba tab thành điều khiển thật:

- **Preferences là nguồn sự thật ở backend** (lưu trong `users.metadata_["preferences"]`):
  `GET/PUT /api/v1/users/me/preferences` trả kèm catalog tool (kèm trạng thái sẵn sàng theo
  cổng readiness), danh sách lệnh từ registry, danh sách mode từ ModeRegistry, và
  `citation_mode_default` của người dùng. Thứ tự resolve citation trở thành:
  trường tường minh > gợi ý của lệnh > preference người dùng > settings mặc định máy chủ.
- **Tools**: toggle ghi vào `disabled_tools`; mount policy loại các tool model-callable
  bị tắt khỏi bề mặt model thấy theo lượt (tool pipeline nội bộ không bị ảnh hưởng).
  Tool chưa đủ điều kiện sẵn sàng (web chưa có key, chưa có skill) khóa kèm lý do.
- **Commands**: toggle ghi vào `disabled_commands`; backend từ chối lệnh bị tắt khi resolve.
- **Modes**: chỉ Normal dùng được; Plan/Deep Research khóa beta cho tới khi có mode thật
  (xem Lát J — J2 đăng ký Plan trong `ModeRegistry` kèm cổng duyệt).
- **MCP**: chưa có adapter — mục MCP trong tab Tools khóa toàn bộ kèm nhãn beta,
  không làm tab riêng cho tới khi có MCP engine.

## Lát I — Timeout hardening: không còn lượt chat treo vô hạn

> Đối chiếu từ DeepTutor + deepseek-harness (đọc code thật trước khi làm):
> - **DeepTutor** chặn ở tầng *lượt chat*: FE có idle timeout mặc định 180s (min 30/max 1800),
>   heartbeat 15s, và `asyncio.wait_for` cục bộ quanh các tool dài.
> - **harness** dùng `AbortSignal`/deadline per-request + `streamIdleTimeoutMs` (mặc định 300s),
>   `llm-retry` gộp *lifetime signal* để cả vòng retry/backoff nằm trong một ngân sách.

Sự cố gốc (phiên `session-094ba65f-...`, lượt 2 chết sau **282s**): một lời gọi
`gateway.complete()` treo, không có trần nào ở tầng gateway; SDK Google/Anthropic còn được
dựng **không có timeout** (mặc định 300–600s của SDK), nên attempt × read-timeout × backoff
cộng dồn vô hạn.

Thiết kế (4 lớp, tất cả ở backend):

1. **Ngân sách tổng cho `complete()`** — `asyncio.wait_for` bọc cả vòng route + attempt +
   backoff: `LLM_COMPLETE_TIMEOUT_SECONDS` (mặc định 120s). Hết ngân sách ⇒ `LLMError`
   code `timeout`, không retry (ngân sách đã cạn).
2. **Trần mỗi attempt `complete()`** — `LLM_COMPLETE_ATTEMPT_TIMEOUT_SECONDS` (mặc định 90s)
   bọc từng lời gọi provider, kể cả khi SDK bỏ qua timeout của chính nó. Timeout ở tầng
   attempt map qua `map_provider_error` ⇒ code `timeout` ⇒ **retryable** theo `RetryPolicy`
   (giữ đúng cấu trúc retry/backoff của gateway).
3. **Deadline tổng cho mỗi attempt stream** — `watch_stream` nay có thêm `total_timeout_s`
   (`LLM_STREAM_ATTEMPT_TIMEOUT_SECONDS`, mặc định 300s) bên cạnh idle watchdog 20s/chunk:
   provider "rỉ" chunk cứ dưới ngưỡng idle cũng không kéo dài attempt vô hạn.
   Grace usage-trailer sau `finish_reason` (1s) được miễn trần, đúng ngữ nghĩa cuối stream.
4. **Timeout xuống SDK** — `AsyncAnthropic(timeout=httpx.Timeout(profile, connect=10s))` và
   `google.genai.Client(http_options=HttpOptions(timeout=<ms>))`, dùng chung profile với
   `AsyncOpenAI` pool (`timeout_for_profile`: default 120s / short 10s / long 300s / stream 120s).
   Khóa cache client của hai adapter nay kèm `timeout_profile` để không dùng lại client dựng
   với profile cũ.

Phạm vi: mọi đường đi qua `LLMGateway` đều được bảo vệ — kể cả `direct_rag_fallback`
(dịch truy vấn qua `complete_once` → cùng ngân sách tổng; synthesis qua `stream` → deadline
attempt). Ngoài ra lớp lượt đã có sẵn `CancellationController` với
`CHAT_STREAM_TOTAL_TIMEOUT_SECONDS=600` nên một lượt chat không thể vượt trần lượt.

- **Đã triển khai (2026-12-16)**: `app/config/settings.py` (3 setting mới),
  `app/services/llm/gateway.py` (ngân sách tổng + trần attempt),
  `app/core/llm/watchdog.py` (deadline tổng theo attempt),
  `app/core/llm/adapters/{anthropic,google}.py` (timeout SDK + cache key),
  `tests/test_llm_timeout_budgets.py` (10 test: attempt treo, backoff bị cắt, stream attempt,
  fallback, timeout SDK).
- **Kiểm chứng**: 108 test gateway/watchdog/native + 100 test lân cận (agent tools, chat
  stream, citation, token tracking, chaos, capability gate) đều pass; test sống trên API
  8000: lượt chat treo trước đây 282s nay settle có trần và trả thông báo lỗi rõ ràng.

## Lát J — Mode thật end-to-end (mode field + ModeRegistry + pause/resume)

> Đối chiếu từ DeepTutor + deepseek-harness (đọc code thật trước khi làm):
> - **DeepTutor** tách "user mode" (mode người dùng chọn → `TurnCapability` có stages riêng)
>   khỏi "tool mode" (PIPELINE / MODEL_CALLABLE); `ask_user` là tool **dừng chính lượt**
>   (`ToolResult.pause_for_user`) cho tới khi người dùng trả lời.
> - **harness** coi plan mode là *trạng thái ghi vết theo phiên* + `exit_plan_mode` để trình
>   bày kế hoạch, và `ask_user_question` là tool có timeout với kết quả pending.

Ba tầng đang thiếu (khảo sát 2026-12-16): request chat **không có** trường `mode`;
`ModeRegistry` chỉ đăng ký `normal` nên mọi lượt luôn chạy Normal; và `ask_user` chưa tồn tại
(`ToolResult` không có trạng thái pause, không có event, không có API trả lời).

### J1 — `mode` đi từ request tới snapshot (đã triển khai)

- `ChatStreamRequest.mode` + `PreparedChatStream.mode`; `ModeRouter.resolve_requested()`
  trả về id canonical **hoặc `None`** (mode lạ/không khả dụng bị *bỏ qua*, không đổi mode
  của lượt) — router chỉ fail-closed về NORMAL khi buộc phải resolve một mode.
- `prepare_stream` resolve mode **trước** mọi thứ khác, vì mode nằm trong hai chỗ dễ
  lẫn lượt: fingerprint của idempotency và scope của semantic cache.
- `initial_state["agent_mode"]` → `ModeRouter.resolve_for_state()` đóng băng
  `ModeSnapshot` cho lượt (state → session → settings).
- **Semantic cache scope theo mode**: hash + khoá Redis gồm mode (`v2:pid:lang:mode:hash`),
  nên cùng một câu hỏi ở Normal và Plan không dùng chung entry (Plan trả lời sau khi duyệt
  kế hoạch, không phải cùng một câu trả lời).
- **Idempotency**: mode nằm trong `metadata_` của run; đổi mode mà giữ nguyên
  `client_request_id` ⇒ 409.
- Frontend: `mode` là **mode id thật** (`selectedModeId` trong store, lưu theo phiên),
  thay cho cờ boolean `isPlanMode` cũ; dropdown mode (hero + composer) dùng chung builder
  `modeDropdown.tsx` và gửi kèm mỗi lượt.

### J2 — Plan mode thật (ModeRegistry + cổng duyệt)

- `_plan_definition()` trong `ModeRegistry`: `loop_strategy=PLAN_GATED_LOOP`,
  `approval_gates=("plan_review",)`, budget profile riêng; đăng ký trong
  `build_default_mode_registry` và bật qua `AGENT_MODES_ENABLED`.
- `ModeSnapshot` giữ thêm `tools_used` + `fallback_route` (snapshot phải đủ dữ liệu để
  điều phối, không chỉ để hiển thị).
- Vòng lặp không viết mới: Plan dùng cùng `AGENT_LOOP` + (a) hướng dẫn plan trong prompt
  planner/reasoner, (b) cổng duyệt tiền-thực-thể — `sandbox.exec` và tool ghi bị chặn tới
  khi người dùng duyệt, (c) tool `plan.exit` trình bày kế hoạch để duyệt.

### J3 — `ask_user` pause/resume

- Tool `ask.user` (model-callable, mount theo `AGENT_ASK_USER_ENABLED`) dừng chính lượt:
  phát event công khai `agent.question`, chờ câu trả lời (có trần thời gian), rồi trả
  chính câu trả lời đó về cho model như một `ToolResult`. Hook phát event đi theo
  `ToolContext.extras["emit_event"]` (host-side, cùng bẩm với bus) — không có channel
  tương tác thì tool fail-closed thay vì treo lượt.
- Broker tương tác (`runtime/interaction.py`): Redis giữ request + answer nên worker khác
  vẫn trả lời được (waiter poll key answer), fallback in-process `asyncio.Event` để cùng
  worker thì tỉnh ngay; **câu trả lời đầu tiên thắng**, gửi hai lần bị từ chối.
- `POST /api/v1/chat/interactions/{id}/answer` là đường trả lời duy nhất, kiểm tra chủ
  sở hữu (403), tồn tại (404) và đã trả lời (409).
- Thời gian chờ người dùng là *thời gian của người*, không phải của run:
  `CancellationController.pause_deadline()` đóng băng `CHAT_STREAM_TOTAL_TIMEOUT_SECONDS`
  trong lúc chờ; các nguồn hủy khác (người dùng dừng, mất kết nối, hết budget) vẫn chạy.
- Giới hạn đã biết: chưa durable qua restart (cần bảng checkpoint) — nếu server chết lúc
  đang chờ, lượt dừng ở đó và người dùng gửi lại.

## Thứ tự thực hiện

Đợt 1 (song song): A (đo token), B (kiểm tra khoảng/toàn văn), C (song song tiền xử lý + tách xác định).
Đợt 2 (song song): D (kho nhỏ đọc hết, sau B), E (loop đa lượt + fast-path, sau C).
Đợt 3: F (citation theo lệnh), G (command registry), H (settings tabs thật), I (timeout hardening).
Đợt 4: J (mode thật end-to-end: J1 mode field → J2 Plan mode → J3 ask_user pause/resume).
