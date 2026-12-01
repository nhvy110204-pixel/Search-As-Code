from app.services.chat.direct_rag_fallback import _is_abstention_answer, _retrieval_limit


def test_direct_rag_recognizes_vietnamese_and_english_abstentions():
    assert _is_abstention_answer("Tài liệu chưa đủ thông tin về tuple.")
    assert _is_abstention_answer("The PDF does not mention tuples.")
    assert _is_abstention_answer("PDF không khẳng định tuple bất biến.")


def test_direct_rag_does_not_mistake_supported_answer_for_abstention():
    assert not _is_abstention_answer("Toán tử gán trong Python là =.")


def test_simple_rag_uses_one_source_even_when_marked_as_fallback():
    assert _retrieval_limit("simple_rag", is_fallback=True) == 1
    assert _retrieval_limit("simple_rag", is_fallback=False) == 1
    assert _retrieval_limit("direct_rag_fallback", is_fallback=True) == 6

