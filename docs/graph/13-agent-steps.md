# 13 — Agent Steps (Planner → Reasoner → Executor → Validators → Finalizer)

> Các bước xử lý có tên trong pipeline grounded của agent: lập kế hoạch và tách facet, suy luận sinh hành động/tool-call, thực thi (kể cả sandbox), kiểm chứng thực thi và trích dẫn, rồi tổng hợp câu trả lời cuối có sửa chữa (repairs).
> ← INDEX: [README.md](README.md)

## 1. Việc của node này

- Node này **làm**: thực thi từng bước của pipeline grounded (được [10](10-agent-runtime.md) `NodeHost` gọi), quản lý state trung gian (`AgentState`), kiểm chứng tính grounded của câu trả lời (số liệu, trích dẫn khớp bằng chứng), và sửa câu trả lời trước khi phát.
- Node này **không làm**: dispatch chiến lược (ở [10](10-agent-runtime.md)); bản thân tool calls (ở [14](14-agent-tools.md) — step chỉ điều phối và kiểm chứng); memory trích xuất cuối lượt (file `memory_extractor.py` nằm ở [15](15-memory.md)).

## 2. File chính

| File | Vai trò | Entry quan trọng |
|---|---|---|
| `app/services/agent/steps/planner.py` | Bước lập kế hoạch: nạp preferences, gọi model tách câu hỏi thành facets/directive, seed facet tracker | `planner_node` |
| `app/services/agent/steps/reasoner.py` | Bước suy luận: model sinh hành động tiếp theo (trả lời hoặc gọi tool) từ working memory | `reasoner_node` |
| `app/services/agent/steps/reasoning.py` | Chuẩn bị ngữ cảnh cho reasoner: dựng working memory trong ngân sách token, trích xuất/gấp query (kể cả tiếng Việt không dấu) | `build_working_memory`, `_extract_retrieve_query`, `_fold_vietnamese` |
| `app/services/agent/steps/executor.py` | Thực thi hành động của reasoner: tool calls qua [14](14-agent-tools.md), chạy code qua [17](17-guardrails-sandbox.md) khi là code SDK, đóng gói observation | `executor_node` |
| `app/services/agent/steps/execution_validator.py` | Kiểm chứng sau thực thi: số liệu trong output phải truy được từ dữ liệu đã lấy, không lặp lại hành động sai | `execution_validator_node` |
| `app/services/agent/steps/observer.py` | Quan sát trạng thái sau mỗi bước (ghi nhận vào state) | `observer_node` |
| `app/services/agent/steps/finalizer.py` | Tổng hợp câu trả lời cuối từ bằng chứng đã kiểm + metadata project, tính câu trả lời dạng compute | `finalizer_node`, `_finalize_compute_answer` |
| `app/services/agent/steps/finalizer_repairs.py` | Sửa câu nháp: cắt mục trống, bỏ đoạn văn chưa được truy xuất, thêm khung phạm vi grounded | repairs trong `finalizer`/`citation_validator` |
| `app/services/agent/steps/citation_validator.py` | Kiểm chứng trích dẫn: marker khớp evidence, đúng trang, đúng khái niệm/điều khoản | `citation_validator_node`, `_validate_compute_answer` |
| `app/services/agent/steps/citation_support.py` | Bộ kiểm tra dùng chung cho validator/finalizer: đối chiếu số, khái niệm, trang, subpart còn thiếu (file lớn nhất node) | `numbers_in_text`, `_missing_answer_facets`, `_citation_page_mismatch` |
| `app/services/agent/steps/evidence_io.py` | Nạp bằng chứng theo lượt từ retrieval artifacts ([07](07-retrieval-search-citations.md)) | `load_turn_evidence`, `EvidenceArtifactLoad` |
| `app/services/agent/steps/agent_state.py` | State kiểu hoá của pipeline (lỗi, turn record/summary) | `AgentState`, `ErrorInfo` |
| `app/services/agent/steps/__init__.py` | Namespace steps | — |

## 3. Flow trong grounded pipeline

```
planner (tách facets + directive, nạp preferences)
→ facet pipeline của [14] thu bằng chứng theo facet (search_loop ở 10 điều phối)
→ reasoner ⇄ executor (nhiều vòng ở mode sac/plan: reasoner sinh code/tool-call,
   executor chạy qua tools/sandbox, execution_validator chặn output không grounded)
→ observer ghi nhận
→ finalizer tổng hợp từ EvidenceRegistry (10) + evidence_io
→ citation_validator kiểm marker/trang/khái niệm; lỗi → finalizer_repairs sửa hoặc hạ cấp
→ (10) memory_extraction_step nếu hợp lệ
```

- Mode `normal` dùng biến thể rút gọn (planner → finalizer → citation_validator) — stages khai báo ở [11](11-agent-modes.md); mode `plan`/`sac` dùng full loop.
- Mọi lời gọi LLM trong steps đều qua [08](08-llm-provider-gateway.md) `prepare_gateway_call` (reasoner/finalizer/citation_support/planner qua facet tools).

## 4. Hợp đồng state

Steps đọc/ghi `AgentState` (dict hoá trong `runtime/state.py` của [10](10-agent-runtime.md)): `directive`, `facets`, `facet_tracker_state`, bằng chứng, `final_answer`/`validated_final_answer`. Step nào ghi đè khoá không thuộc quyền sở hữu của nó sẽ phá vòng lặp — tôn trọng khóa của từng bước (nhất là `validated_final_answer` chỉ finalizer/citation_validator được đặt).

## 5. Invariants / gotchas

- **Grounded là luật**: số liệu trong câu trả lời phải truy được về dữ liệu đã lấy (`execution_validator` + `citation_validator` + numeric consistency ở [14](14-agent-tools.md)). Nới luật này = trả lời bịa; siết là nguyên nhân phổ biến nhất khiến câu trả lời bị cắt/hạ cấp.
- `citation_support.py` là nơi tập trung các luật đối chiếu (số, trang, khái niệm, điều khoản, subpart thiếu) — sửa luật trích dẫn sửa ở đây, đừng rải logic vào từng validator.
- Planner nạp preferences ([02](02-auth-users-settings.md)) và memory recall ([15](15-memory.md)) **trước** khi tách facet: đổi thứ tự này sẽ làm memory/preference không còn ảnh hưởng kế hoạch.
- `reasoning.py` có xử lý query tiếng Việt không dấu (`_fold_vietnamese`, biến thể query ngắn) — sửa retrieval query ở đây ảnh hưởng trực tiếp [07](07-retrieval-search-citations.md).

## 6. Liên kết graph

- **Upstream**: [10](10-agent-runtime.md) `NodeHost`/grounded runner gọi steps; [11](11-agent-modes.md) stages quyết định step nào chạy.
- **Downstream**: [14](14-agent-tools.md) tools/facet pipeline; [17](17-guardrails-sandbox.md) sandbox; [07](07-retrieval-search-citations.md) citation evidence; [08](08-llm-provider-gateway.md); [15](15-memory.md) (qua memory_extractor ở node 15).

## 7. Test liên quan

`tests/test_react_nodes.py`, `tests/test_planner_parallel_seed.py`, `tests/test_compute_completion.py`, `tests/test_band_consistency.py`, `tests/test_quality_gate.py`, `tests/test_phase7_citations.py`, `tests/test_response_language.py`, `tests/test_citation_codeblocks.py`, `tests/test_citation_mode.py`
