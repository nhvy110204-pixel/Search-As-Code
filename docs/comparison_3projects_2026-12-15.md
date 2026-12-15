# Đối chứng 3 dự án — cùng model, cùng tài liệu, cùng bộ câu (2026-12-15)

## Thiết lập

- Model chung: `gpt-4o-mini` (cả ba dự án).
- Tài liệu chung: hai PDF fixture (`live_test_leave_policy.pdf`, `live_test_attendance_rules.pdf`).
  - RAGFlash: project "Test SaC - Chinh sach van hanh 2026" (đã ingest sẵn), chạy qua browser (Free/platform).
  - DeepTutor: KB `compare-kb` (LlamaIndex, 2 docs) trong container cổng 3782, gắn vào chat qua Resources.
  - deepseek-harness: đọc bản text xuất ra từ cùng hai PDF tại `compare_corpus/*.txt` trong workspace (retrieval = đọc trọn file, là trần trên chứ không phải RAG).
- Câu hỏi: q1, q2b, q3 trong `tests/eval_golden/questions.json` (phiên mới cho từng câu).
- Chấm: grader của bộ eval (regex facet + marker `[n]`), đối chiếu thêm bằng mắt cho các facet chuỗi-format ([n] không có ở hai dự án mẫu).

## Kết quả theo facet (grader nghiêm ngặt / đúng ngữ nghĩa)

| Câu | RAGFlash | DeepTutor | deepseek-harness |
|---|---|---|---|
| q1 (5 facet) | 4/5 — **sai số ngày phép: 16 thay vì 18** (nêu đúng 7 năm nhưng áp khoảng "3 đến dưới 5 năm") | 4/5 (thiếu marker [n]; nội dung đúng trọn) | 4/5 (thiếu marker [n]; nội dung đúng trọn) |
| q2b (8 facet) | **8/8** | 5/8 — **sai phân bổ lương: 0 ngày 70%, 3 ngày không lương** (đúng phải 3 ngày 70%, 0 không lương) | 7/8 ngữ nghĩa (grader trừ thêm facet cấm-gán-70% do câu chữ "đợt nghỉ 8 ngày…hưởng 70%"; thiếu [n]) |
| q3 (7 facet) | 6/7 grader (thiếu mẫu chữ "ngày thứ 1"; ngữ nghĩa đúng trọn) | 6/7 ngữ nghĩa (thiếu [n]) | 6/7 (thiếu [n]; nội dung đúng trọn) |
| **Tổng** | **18/20** | **15/20 ngữ nghĩa** | **17/20 ngữ nghĩa** |

Thời gian/tokens quan sát: DeepTutor 8–11s, ~9.1–9.4K tok/câu (1 lần Retrieve); harness 10–38s, 20–27K tok/câu (đọc trọn 2 file); RAGFlash 16–24s, vài trăm output token (4–6 bước facet pipeline + verify).

## Quan sát luồng

- **DeepTutor — một lần retrieve rồi trả lời.** Mỗi câu chỉ có đúng một tool-call `LlamaIndex Retrieve` (query = nguyên câu hỏi), không vòng kiểm chứng/sửa. Nhanh và rẻ, nhưng câu 2b cho thấy điểm yếu cố hữu: truy xuất một phát không bảo đảm chứa đủ mọi mệnh đề ràng buộc (Điều 3.2 về 70% bị bỏ sót hoặc bị áp sai) và model tự suy diễn phần còn lại thành "3 ngày không lương". Không có lớp kiểm tra số học hay entailment nào bắt lại.
- **deepseek-harness — đọc trọn tài liệu.** Hai lần `Read` lấy cả hai file vào ngữ cảnh (kèm các lớp context-injection quan sát được trên UI: runtime-context, skill-catalog, time-context), rồi lập luận một mạch. Tránh được lỗi truy xuất nhưng tốn tokens gấp 2–3 lần; câu 2b vẫn loanh quanh ở ngưỡng 22 ngày công trước khi chốt mức cắt 50% ở phần tóm tắt. Không có trích dẫn dạng [n] (dẫn theo "Điều 3" bằng lời văn).
- **RAGFlash — pipeline theo facet + verifier.** Câu 2b và 3 đúng trọn; câu 1 lộ lỗi mới: **chọn sai khoảng thâm niên** (7 năm nhưng áp bảng 3–<5 năm → 16 ngày) mà cả verifier lẫn kiểm tra số học hiện tại đều không bắt, vì `numeric_consistency` chỉ kiểm tổng phân bổ ngày lương, chưa kiểm quan hệ "giá trị suy ra phải nằm trong khoảng đã nêu".

## Việc nên làm tiếp cho RAGFlash (ưu tiên giảm dần)

1. **Kiểm tra nhất quán theo khoảng (band consistency)**: mở rộng lớp kiểm tra xác định — khi draft nêu một khoảng dạng "từ đủ X đến dưới Y" kèm giá trị suy ra (thâm niên, số ngày, %) thì giá trị phải nằm trong khoảng; vi phạm thì sửa lại một lần như nhánh numeric hiện có. Đây là lỗi q1 quan sát trực tiếp.
2. **Sửa eval runner ép đường platform**: runner gửi chat/stream không kèm `llm_key_id` nên backend chọn BYOK mới nhất của tài khoản (khóa Google đang 503 "high demand" → circuit breaker mở, cả lượt eval fail 0ms). Runner cần tái lập đúng lựa chọn Free/platform như browser (đặt `llm_key_id` của phiên như FE làm) để đo đúng đường production mặc định.
3. **Giữ facet grouping + numeric checker** — đối chứng cho thấy đây là điểm RAGFlash hơn hẳn luồng một phát của DeepTutor ở câu số học đa ràng buộc.
4. **Chấm retrieval riêng bằng thước kiểu `deeptutor kb eval`** (Recall@k/Precision/nDCG trên gold passages) để tách lỗi truy xuất khỏi lỗi lập luận khi phân tích các câu fail sau này.
5. Cân nhắc fast-path một phát cho câu đơn giản (DeepTutor 8–11s so với 16–24s) — chỉ khi verifier đạt ngay lượt đầu; không đánh đổi độ đúng ở câu đa facet.

## Bằng chứng từ log thật của hai dự án mẫu

### DeepTutor (`chat_history.db` → `turn_events`, trích từ container)

- Luồng một lượt: `stage_start(responding)` → retrieval tiền nạp (`call_kind=rag_retrieval`, query = nguyên văn câu hỏi, gọi embeddings thật `POST /v1/embeddings 200`, "Retrieved 3486 characters of grounded context") → event `sources` (chunks kèm `evidence_text` đầy đủ, `source_digest`, `parser_signature`, `page_index`, score) → một vòng agent `Exploring` → stream `content` → `result`/`done`.
- Lượt q2b: `rounds=1, tool_steps=0` — sau retrieval tiền nạp, model trả lời thẳng, không gọi thêm tool nào; `context_budget.used_tokens=14007`.
- **Nguyên nhân sai q2b nằm trong log**: `evidence_text` của chunk đầu chứa trọn Điều 3.1+3.2+3.3 (kể cả mệnh đề 70%), nhưng đáp án vẫn viết "0 ngày hưởng 70% (vì bạn chưa vượt quá 20 ngày)" trong khi 15+8=23. Đây là lỗi lập luận của model, không phải lỗi truy xuất — và không có khâu kiểm chứng nào phía sau để bắt lại.
- Lượt CLI chạy song song server bị ghi nhận `status=failed` với `turn_recovery/error` (xung đột seq khi ghi cùng store) — CLI và server không an toàn khi chạy đồng thời trên cùng một home.

### deepseek-harness (`session.v4.jsonl.zstd`, giải nén tại máy)

- Mỗi lượt đúng 2 step, tất cả đều là event có seq: `turn/start` → `system/message` (9.111 ký tự, dạng các text block theo section) → 4 `user/message` (câu hỏi thật + 3 khối tiêm: runtime-context ~2,3K ký tự gồm cwd/chính sách file, skill-catalog ~5,9K ký tự liệt kê toàn bộ skill, time-context ~0,8K) → `request/header+context` (provider/model cửa sổ 128k) → `assistant/message` chứa **hai tool-call `read` song song trong cùng một message** → `tool/call`×2 + `tool/result`×2 (role `tool`, ghép cặp theo callId) → `step/end` → step 2 trả lời text → `turn/end`.
- Không có cache/tái sử dụng kết quả đọc giữa các lượt: lượt 2 (q1) đọc lại cả hai file y hệt lượt 1, dù cache phía provider đạt 42–68%.
- Có thêm một lượt gọi LLM phụ `session/title-llm-request` để đặt tiêu đề phiên — chi phí cố định mỗi phiên mới.
- Ưu điểm thấy rõ từ log: mọi thứ model nhìn thấy đều khôi phục được nguyên văn từ log (cả system prompt lẫn các khối tiêm), nên việc đối chiếu prompt thực gửi rất dễ.

### Đối chiếu với RAGFlash

Bảng `agent_tool_calls` của mình đã ghi từng lần gọi (args/result rút gọn, trạng thái, thời lượng, mode) nhưng chưa ghi nguyên văn ngữ cảnh model nhìn thấy như harness; phần `turn_events.sources` của DeepTutor (gồm `evidence_text` + digest + parser signature) gần với `EvidenceRecord` của mình nhất. Hướng cải thiện từ log: xuất được một bản "model-visible replay" cho mỗi lượt (system + working memory + bằng chứng đã gắn số) phục vụ debug và chấm lại offline.

## Ghi chú hạ tầng trong lúc test

- RAGFlash eval qua API hai lần fail toàn bộ vì lý do ở mục 2 (không phải lỗi agent): provider Google BYOK trả 503, circuit breaker (ngưỡng 5 lỗi, hồi phục 60s) mở và mọi lượt sau fail tức thì. Key OpenAI platform kiểm tra trực tiếp vẫn 200.
- DeepTutor CLI trong container xung đột ghi phiên với server đang chạy (`Turn event conflict seq=...`) và khóa file môi trường — chạy đối chứng bằng giao diện web thì ổn định.
- KB tạo bằng CLI trong container phải sửa quyền thư mục (`chown`) trước khi giao diện ghi index.
