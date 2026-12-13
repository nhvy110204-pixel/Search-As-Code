from app.services.chat.simple_rag import should_use_simple_rag


def test_routes_short_document_grounded_fact_question():
    assert should_use_simple_rag("Dựa trên PDF, toán tử nào dùng để gán biến?")
    assert should_use_simple_rag(
        "Trong Python Programming.pdf, ký hiệu nào đặt giữa tên biến và giá trị khi gán biến?"
    )
    # Document cue via legal-document nouns ("theo mẫu nội quy").
    assert should_use_simple_rag(
        "Theo mẫu nội quy lao động, thời giờ làm việc buổi sáng là mấy giờ?"
    )
    # Single-fact cue alone suffices (no explicit document reference).
    assert should_use_simple_rag("Nghỉ phép năm được mấy ngày trong một năm?")
    assert should_use_simple_rag("Hàm len() dùng để làm gì?")


def test_self_contained_question_with_history_still_routes():
    # History alone no longer blocks routing: only follow-up-shaped
    # questions (short or anaphoric) stay on the agent path.
    assert should_use_simple_rag(
        "Trong PDF, hàm open() có mode nào?",
        [{"role": "user", "content": "cho tôi hỏi về file"}],
    )


def test_keeps_complex_and_follow_up_questions_on_agent_path():
    assert not should_use_simple_rag("Theo tài liệu, Python tốt và không tốt ở điểm nào? Hãy so sánh chi tiết.")
    # Follow-up continuing the prior turn stays on the agent path.
    assert not should_use_simple_rag(
        "Vậy nó có mode nào?",
        [{"role": "user", "content": "hàm open() có mode nào"}],
    )
    assert not should_use_simple_rag(
        "Còn điều đó thì sao?",
        [{"role": "user", "content": "trước đó hỏi về nghị định"}],
    )
    # Short continuation-shaped questions with history stay on agent too.
    assert not should_use_simple_rag(
        "Là mấy giờ?",
        [{"role": "user", "content": "buổi sáng làm từ mấy giờ"}],
    )


def test_does_not_route_general_chat_or_multi_question_requests():
    assert not should_use_simple_rag("Xin chào")
    assert not should_use_simple_rag("Theo PDF, toán tử nào? Và nó khác gì với ==?")
