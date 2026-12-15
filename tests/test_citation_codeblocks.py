from app.services.agent.steps.citation_validator import (
    _missing_answer_facets,
    _remove_unverified_sentences,
    _uncited_factual_sentences,
)


def test_uncited_factual_sentences_ignores_fenced_code_blocks():
    answer = (
        "Python hỗ trợ kiểu số nguyên `int` và số thực `float` [1].\n\n"
        "```python\n"
        "x = 10\n"
        "y = 3.14\n"
        "print(type(x), type(y))\n"
        "```\n"
    )
    assert _uncited_factual_sentences(answer) == []


def test_remove_unverified_sentences_preserves_fenced_code_and_valid_bullets():
    answer = (
        "1. So sánh kiểu int và float:\n"
        "- `int` biểu diễn số nguyên không giới hạn độ lớn [1].\n"
        "- `float` biểu diễn số thực dấu phẩy động [1].\n"
        "- Thông tin sai lệch cần bỏ [2].\n\n"
        "2. Ví dụ code:\n"
        "```python\n"
        "x = 5\n"
        "y = 2.5\n"
        "print(x + y)\n"
        "```\n"
    )
    cleaned = _remove_unverified_sentences(answer, {"2"})
    assert "`int` biểu diễn số nguyên" in cleaned
    assert "`float` biểu diễn số thực" in cleaned
    assert "Thông tin sai lệch" not in cleaned
    assert "```python" in cleaned
    assert "x = 5" in cleaned
    assert "print(x + y)" in cleaned


def test_table_rows_are_atomic_in_citation_filtering():
    # Regression (observed live on browser): sentence-splitting table rows
    # kept only the fragment containing the citation marker, destroying
    # every row of a grounded table answer.
    answer = (
        "| Ngưỡng | Giá trị | Đối tượng | Nguồn |\n"
        "|---|---|---|---|\n"
        "| Mật khẩu hết hạn sau | 90 ngày kể từ lần đổi gần nhất | Người dùng thường | [1] |\n"
        "| Khóa tài khoản sau | 5 lần nhập sai liên tiếp. Tự mở lại sau 30 phút | Người dùng thường | [1] |\n"
        "| Mật khẩu hết hạn (dịch vụ) | 180 ngày và không bao giờ bị khóa | Tài khoản dịch vụ | [2] |\n"
    )
    assert _uncited_factual_sentences(answer) == []
    cleaned = _remove_unverified_sentences(answer, {"2"})
    assert "90 ngày kể từ lần đổi gần nhất" in cleaned
    assert "5 lần nhập sai liên tiếp. Tự mở lại sau 30 phút" in cleaned
    assert "Người dùng thường" in cleaned
    # Row whose only citation is invalid is dropped whole, header survives
    # because supported rows remain.
    assert "180 ngày và không bao giờ bị khóa" not in cleaned
    assert "| Ngưỡng | Giá trị | Đối tượng | Nguồn |" in cleaned


_EXCERPT_LEAVE = (
    "Nghỉ phép năm của người lao động là 12 ngày trong một năm "
    "theo quy định của công ty về nghỉ phép hằng năm."
)


def test_table_row_rescue_keeps_supported_cells_and_blanks_fabricated_ones():
    answer = (
        "| Khoản mục | Nội dung bịa | Nguồn |\n"
        "|---|---|---|\n"
        "| Nghỉ phép năm của người lao động là 12 ngày trong một năm "
        "| Mọi nhân viên được nghỉ thêm 99 ngày phép vào mỗi tuần làm việc "
        "| [1] |\n"
    )
    cleaned = _remove_unverified_sentences(
        answer,
        set(),
        [("1", 0, "whole row claim")],
        {"1": _EXCERPT_LEAVE},
    )
    assert "Nghỉ phép năm của người lao động là 12 ngày trong một năm" in cleaned
    assert "99 ngày phép" not in cleaned
    assert "—" in cleaned
    # Column count and table structure are preserved.
    row_lines = [line for line in cleaned.splitlines() if "12 ngày" in line]
    assert len(row_lines) == 1
    assert row_lines[0].count("|") == answer.splitlines()[2].count("|")
    assert cleaned.splitlines()[0].startswith("| Khoản mục |")


def test_table_row_rescue_does_not_keep_invalid_marker_cells():
    answer = (
        "| Khoản mục | Nội dung | Nguồn |\n"
        "|---|---|---|\n"
        "| Nghỉ phép năm của người lao động là 12 ngày trong một năm "
        "| Mọi nhân viên được nghỉ thêm 99 ngày phép vào mỗi tuần làm việc "
        "| [1] |\n"
    )
    # Marker globally invalid: no rescue, and the marker must vanish.
    cleaned = _remove_unverified_sentences(
        answer, {"1"}, [("1", 0, "whole row claim")], {"1": _EXCERPT_LEAVE}
    )
    assert "12 ngày trong một năm" not in cleaned
    assert "[1]" not in cleaned


def test_table_row_without_marker_sources_keeps_old_atomic_behaviour():
    answer = (
        "| Khoản mục | Nội dung | Nguồn |\n"
        "|---|---|---|\n"
        "| Nghỉ phép năm của người lao động là 12 ngày trong một năm | x | [1] |\n"
    )
    cleaned = _remove_unverified_sentences(answer, set(), [("1", 0, "claim")])
    assert "12 ngày trong một năm" not in cleaned


def test_uncited_factual_sentences_ignores_structural_headings():
    # Regression (salary/KPI browser test): drafts now open each part with
    # a markdown heading; headings are labels, not factual claims, and must
    # not be flagged as uncited (that rejected otherwise-supported drafts).
    answer = (
        "## Lương cơ bản tháng này\n"
        "Nhân viên thuộc ngạch B có lương cơ bản là **20.000.000 đồng/tháng** "
        "và được cộng hệ số thâm niên **10%** [1].\n\n"
        "## Tiền thưởng KPI tháng này\n"
        "Tiền thưởng KPI là 150% lương cơ bản [2].\n\n"
        "## Tổng thu nhập tháng này\n"
        "**Tổng thu nhập:**\n"
        "Tổng thu nhập là 22.000.000 + 33.000.000 = 55.000.000 đồng [1], [2]."
    )
    assert _uncited_factual_sentences(answer) == []


def test_uncited_factual_sentences_ignores_equation_lines():
    # Regression (salary/KPI browser test): derived-amount equations are
    # arithmetic restatements of already-cited premises, not new claims.
    answer = (
        "## Lương cơ bản tháng này\n"
        "Nhân viên thuộc ngạch B có lương cơ bản là **20.000.000 đồng/tháng** [1]. "
        "20.000.000 + (10% x 20.000.000) = 20.000.000 + 2.000.000 = **22.000.000 đồng**.\n"
        "150% x 22.000.000 = 33.000.000 đồng.\n"
        "22.000.000 + 33.000.000 = 55.000.000 đồng."
    )
    assert _uncited_factual_sentences(answer) == []


def test_uncited_paragraph_with_trailing_citation_passes():
    answer = (
        "## Lương cơ bản tháng này\n"
        "Nhân viên thuộc ngạch B có lương cơ bản là 20.000.000 đồng/tháng. "
        "Với thâm niên 6 năm, nhân viên được cộng thêm hệ số thâm niên 10% "
        "nên lương cơ bản tháng này là 22.000.000 đồng [1]."
    )
    assert _uncited_factual_sentences(answer) == []
    # Same paragraph with no marker anywhere still flags its sentences.
    uncited = _uncited_factual_sentences(answer.replace(" [1]", ""))
    assert uncited


def test_uncited_synthesis_sentence_after_cited_claims_passes():
    # Regression (salary/KPI /compare test): a concluding synthesis
    # sentence restating already-cited definitions was flagged uncited,
    # rejecting the whole facet twice. Synthesis lead-ins are exempt only
    # after an earlier marker exists in the draft.
    answer = (
        "## Định nghĩa trong từng tài liệu\n"
        "- **Quy chế Lương**: \"Ngày làm việc\" là các ngày từ Thứ Hai đến Thứ Sáu [2].\n"
        "- **Quy định KPI**: \"Ngày làm việc\" là mọi ngày trừ Chủ nhật [5].\n"
        "Sự khác biệt chính giữa hai định nghĩa là quy chế Lương chỉ tính các ngày từ Thứ Hai đến Thứ Sáu.\n"
        "Điều này dẫn đến ảnh hưởng khác nhau trong việc chấm công và tính lương của nhân viên."
    )
    assert _uncited_factual_sentences(answer) == []
    # Without any earlier marker the same synthesis sentences stay flagged.
    uncited = _uncited_factual_sentences(answer.replace(" [2]", "").replace(" [5]", ""))
    assert uncited


def test_uncited_factual_sentences_still_flags_uncited_claim_under_heading():
    answer = (
        "## Lương cơ bản tháng này\n"
        "Nhân viên thuộc ngạch B có lương cơ bản là 99.000.000 đồng mỗi tháng "
        "theo bảng lương hiện hành của công ty."
    )
    uncited = _uncited_factual_sentences(answer)
    assert len(uncited) == 1
    assert "99.000.000" in uncited[0]


def test_missing_answer_facets_general_comparison_does_not_require_legal_articles():
    directive = "So sánh các kiểu dữ liệu cơ bản trong Python Programming.pdf"
    answer = (
        "`int` dùng cho số nguyên, trong khi `float` dùng cho số thực có phần thập phân [1]."
    )
    assert _missing_answer_facets(directive, answer) == []
