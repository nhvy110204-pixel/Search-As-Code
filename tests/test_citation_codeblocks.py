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


def test_missing_answer_facets_general_comparison_does_not_require_legal_articles():
    directive = "So sánh các kiểu dữ liệu cơ bản trong Python Programming.pdf"
    answer = (
        "`int` dùng cho số nguyên, trong khi `float` dùng cho số thực có phần thập phân [1]."
    )
    assert _missing_answer_facets(directive, answer) == []
