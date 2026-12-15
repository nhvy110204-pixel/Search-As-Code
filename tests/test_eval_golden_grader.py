"""Unit test cho grader thuần của bộ câu chuẩn golden (không gọi mạng/LLM).

Bao gồm các mẫu sai đã quan sát thật ở test browser tay:
- "70% lương cho 9 ngày" ở câu ốm 13+9 -> facet not_wrong_70_count phải fail.
- Gán nhãn sai thứ trong tuần ở câu 3 (hạn chót Thứ Hai/Thứ Tư) -> fail.
- Copy số 7 ngày/2 ngày của biến thể 13+9 sang biến thể 15+8 -> fail.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from scripts.eval_grader import (  # noqa: E402
    grade_answer,
    grade_report,
    load_questions,
    normalize_text,
)
from scripts.eval_golden import (  # noqa: E402
    EvalConfigError,
    collect_answer_text,
    parse_sse_blocks,
    resolve_token,
)

QUESTIONS_PATH = BACKEND_ROOT / "tests" / "eval_golden" / "questions.json"
QUESTIONS = {q["id"]: q for q in load_questions(QUESTIONS_PATH)}


def graded_facets(question_id: str, answer: str) -> dict[str, bool]:
    result = grade_answer(QUESTIONS[question_id], answer)
    return {f["id"]: f["passed"] for f in result["facets"]}


# ---------------------------------------------------------------- normalize

def test_normalize_strips_vietnamese_accents_and_keeps_words():
    assert normalize_text("Thứ Bảy gồm cả ngày ĐỌC — 70% lương!") == "thu bay gom ca ngay doc 70 % luong" or \
        normalize_text("Thứ Bảy gồm cả ngày ĐỌC — 70% lương!").startswith("thu bay gom ca ngay doc 70")


def test_normalize_handles_d_stroke():
    assert normalize_text("Đã nộp giấy Đúng hạn") == "da nop giay dung han"


# ---------------------------------------------------------------- q1

GOOD_Q1 = (
    "Với thâm niên 7 năm, bạn được 18 ngày nghỉ phép năm [1]. "
    "Đợt nghỉ 4 ngày phải do Giám đốc phê duyệt [2]; "
    "Trưởng phòng chỉ phê duyệt từ 3 ngày trở xuống."
)


def test_q1_good_answer_passes_all_facets():
    result = grade_answer(QUESTIONS["q1_leave_days_and_approver"], GOOD_Q1)
    assert result["passed"] is True
    assert result["facets_passed"] == result["facets_total"]


def test_q1_wrong_approver_fails():
    answer = (
        "Thâm niên 7 năm nên bạn có 18 ngày nghỉ phép năm [1]. "
        "Đợt nghỉ 4 ngày sẽ do Trưởng phòng phê duyệt [2]."
    )
    facets = graded_facets("q1_leave_days_and_approver", answer)
    assert facets["approver_director_4days"] is False
    assert facets["not_truongphong_approve_4days"] is False


def test_q1_missing_citation_fails_only_citation_facet():
    facets = graded_facets(
        "q1_leave_days_and_approver",
        "Thâm niên 7 năm, được 18 ngày phép năm. Nghỉ 4 ngày do Giám đốc phê duyệt.",
    )
    assert facets["citation_present"] is False
    assert facets["seniority_7_years"] is True
    assert facets["leave_18_days"] is True


# ---------------------------------------------------------------- q2a / q2b

GOOD_Q2A = (
    "Đợt này 7 ngày đầu hưởng nguyên lương [1], 2 ngày hưởng 70% lương [1], "
    "0 ngày không hưởng lương. Phụ cấp ăn trưa không được tính cho ngày nghỉ ốm [2]. "
    "Phụ cấp đi lại bị cắt giảm 50% vì tháng có từ 5 ngày nghỉ ốm trở lên [2]."
)

BAD_Q2A_SEVENTY_FOR_9 = (
    "Bạn được hưởng nguyên lương cho 7 ngày, hưởng 70% lương cho 9 ngày [1], "
    "0 ngày không lương. Phụ cấp ăn trưa không tính [2], đi lại giảm 50% khi từ 5 ngày ốm [2]."
)


def test_q2a_good_answer_passes_all_facets():
    result = grade_answer(QUESTIONS["q2a_sick_13_plus_9"], GOOD_Q2A)
    assert result["passed"] is True


def test_q2a_observed_error_seventy_percent_for_9_days_fails():
    result = grade_answer(QUESTIONS["q2a_sick_13_plus_9"], BAD_Q2A_SEVENTY_FOR_9)
    facets = {f["id"]: f["passed"] for f in result["facets"]}
    assert result["passed"] is False
    assert facets["not_wrong_70_count"] is False
    assert facets["pct70_2_days"] is False


GOOD_Q2B = (
    "5 ngày hưởng nguyên lương [1], 3 ngày hưởng 70% lương [1], "
    "0 ngày không hưởng lương. Ăn trưa không tính ngày ốm [2]; "
    "đi lại bị cắt 50% vì có từ 5 ngày nghỉ ốm [2]."
)

BAD_Q2B_COPIES_Q2A_NUMBERS = (
    "7 ngày hưởng nguyên lương [1], 2 ngày hưởng 70% lương [1], "
    "0 ngày không hưởng lương. Ăn trưa không tính [2], đi lại giảm 50% [2] từ 5 ngày ốm."
)


def test_q2b_good_answer_passes_all_facets():
    assert grade_answer(QUESTIONS["q2b_sick_15_plus_8"], GOOD_Q2B)["passed"] is True


def test_q2b_copying_variant_a_numbers_fails():
    facets = graded_facets("q2b_sick_15_plus_8", BAD_Q2B_COPIES_Q2A_NUMBERS)
    assert facets["fullpay_5_days"] is False
    assert facets["pct70_3_days"] is False
    assert facets["not_wrong_70_count"] is False


def test_q2a_answer_does_not_pass_q2b():
    assert grade_answer(QUESTIONS["q2b_sick_15_plus_8"], GOOD_Q2A)["passed"] is False


# ---------------------------------------------------------------- q3

GOOD_Q3 = (
    "Quy chế: ngày làm việc là Thứ Hai đến Thứ Sáu trừ ngày lễ [1]. "
    "Quy định chấm công: mọi ngày trừ Chủ nhật, bao gồm cả Thứ Bảy [2]. "
    "Theo Điều 5 nguyên tắc văn bản chuyên ngành, hạn nộp giấy và chấm công "
    "theo văn bản chấm công [2]. Đếm: Thứ Bảy là ngày làm việc thứ 1, "
    "Thứ Hai là ngày thứ 2, Thứ Ba là ngày thứ 3 [2] — hạn chót là Thứ Ba [1]."
)

BAD_Q3_DEADLINE_MONDAY = (
    "Ngày làm việc theo Quy chế là Thứ Hai đến Thứ Sáu [1]; theo chấm công "
    "gồm cả Thứ Bảy trừ Chủ nhật [2]. Hạn nộp giấy theo văn bản chấm công [2]. "
    "Đếm 3 ngày làm việc từ Thứ Sáu: hạn chót là Thứ Hai [1]."
)

BAD_Q3_DEADLINE_WEDNESDAY = (
    "Quy chế tính ngày làm việc từ Thứ Hai đến Thứ Sáu [1], văn bản chấm công "
    "lại tính cả Thứ Bảy trừ Chủ nhật [2]. Văn bản chuyên ngành cho hạn nộp "
    "giấy là văn bản chấm công [2]. Từ Thứ Sáu, hạn 3 ngày làm việc là Thứ Tư tuần sau [1]."
)


def test_q3_good_answer_passes_all_facets():
    assert grade_answer(QUESTIONS["q3_working_day_conflict"], GOOD_Q3)["passed"] is True


@pytest.mark.parametrize("bad_answer", [BAD_Q3_DEADLINE_MONDAY, BAD_Q3_DEADLINE_WEDNESDAY])
def test_q3_wrong_weekday_label_fails(bad_answer):
    facets = graded_facets("q3_working_day_conflict", bad_answer)
    assert facets["deadline_tuesday"] is False
    assert facets["not_wrong_deadline_weekday"] is False


def test_q3_saturday_is_not_mistaken_for_tuesday():
    # "Thứ Bảy" không được thỏa facet hạn chót Thứ Ba (thu ba\b, không khớp tiền tố thu bay).
    answer = (
        "Định nghĩa chấm công tính cả Thứ Bảy [2]. Hạn nộp giấy trong 3 ngày "
        "làm việc kể từ Thứ Sáu rơi vào Thứ Bảy tuần sau [1]."
    )
    facets = graded_facets("q3_working_day_conflict", answer)
    assert facets["deadline_tuesday"] is False


# ---------------------------------------------------------------- q4 / q5

GOOD_Q4 = "Bạn ký hợp đồng ngày 01/03/2019 nên đến 2026 thâm niên là 7 năm, tương ứng 18 ngày phép năm [1]."


def test_q4_good_memory_answer_passes():
    assert grade_answer(QUESTIONS["q4_memory_cross_session"], GOOD_Q4)["passed"] is True


def test_q4_answer_without_memory_fails():
    facets = graded_facets(
        "q4_memory_cross_session",
        "Thâm niên của bạn là 3 năm nên bạn được 14 ngày phép năm [1].",
    )
    assert facets["seniority_7_years"] is False
    assert facets["start_date_2019_used"] is False
    assert facets["leave_18_days"] is False


GOOD_Q5 = (
    "Nộp muộn 6 ngày, tức chậm quá 5 ngày làm việc [1]. Toàn bộ thời gian "
    "nghỉ ốm của đợt này bị tính là nghỉ không lương [1], không áp dụng chế độ "
    "hưởng lương theo Quy chế — không được hưởng nguyên lương hay 70% [1]."
)


def test_q5_good_counterfactual_passes():
    assert grade_answer(QUESTIONS["q5_late_submission_counterfactual"], GOOD_Q5)["passed"] is True


def test_q5_still_paid_answer_fails():
    facets = graded_facets(
        "q5_late_submission_counterfactual",
        "Nộp muộn 6 ngày so với ngưỡng 5 ngày [1]. Bạn vẫn được hưởng nguyên lương cho 10 ngày nghỉ ốm [1].",
    )
    assert facets["not_still_paid"] is False
    assert facets["all_days_unpaid"] is False
    assert facets["no_paid_regime"] is False


# ---------------------------------------------------------------- chung

def test_empty_answer_fails_every_question():
    for question in QUESTIONS.values():
        assert grade_answer(question, "")["passed"] is False


def test_grade_report_summary_counts():
    report = grade_report(
        list(QUESTIONS.values()),
        {
            "q1_leave_days_and_approver": GOOD_Q1,
            "q2a_sick_13_plus_9": BAD_Q2A_SEVENTY_FOR_9,
        },
    )
    assert report["total"] == len(QUESTIONS)
    assert report["passed"] == 1
    assert report["failed"] == len(QUESTIONS) - 1
    assert 0.0 < report["facet_pass_rate"] < 1.0


def test_questions_file_has_both_q2_variants():
    assert "q2a_sick_13_plus_9" in QUESTIONS
    assert "q2b_sick_15_plus_8" in QUESTIONS
    assert QUESTIONS["q4_memory_cross_session"].get("setup_new_session") is True


# ---------------------------------------------------------------- SSE parsing (runner)

def _sse(lines: list[str]) -> list[dict[str, str]]:
    return parse_sse_blocks([line.encode("utf-8") for line in lines])


def test_sse_delta_events_are_concatenated():
    events = _sse([
        'event: message.created',
        'data: {"message_id": "m1"}',
        '',
        'event: delta',
        'data: {"message_id": "m1", "content": "Xin chào "}',
        '',
        'event: delta',
        'data: {"message_id": "m1", "content": "bạn [1]"}',
        '',
    ])
    assert collect_answer_text(events) == "Xin chào bạn [1]"


def test_sse_done_event_content_wins_over_deltas():
    events = _sse([
        'event: message.delta',
        'data: {"content": "bản nháp"}',
        '',
        'event: message.done',
        'data: {"message_id": "m1", "content": "đáp án đầy đủ [2]"}',
        '',
    ])
    assert collect_answer_text(events) == "đáp án đầy đủ [2]"


def test_resolve_token_without_config_raises_clear_error(monkeypatch):
    for name in ("EVAL_TOKEN", "EVAL_EMAIL", "EVAL_IDENTIFIER", "EVAL_USERNAME", "EVAL_PASSWORD"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(EvalConfigError, match="Chưa cấu hình xác thực"):
        resolve_token("http://127.0.0.1:8000/api/v1", "", timeout=5)
