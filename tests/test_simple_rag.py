from app.services.chat.simple_rag import should_use_simple_rag


def test_routes_short_document_grounded_fact_question():
    assert should_use_simple_rag("Dựa trên PDF, toán tử nào dùng để gán biến?")
    assert should_use_simple_rag(
        "Trong Python Programming.pdf, ký hiệu nào đặt giữa tên biến và giá trị khi gán biến?"
    )


def test_keeps_complex_and_follow_up_questions_on_agent_path():
    assert not should_use_simple_rag("Theo tài liệu, Python tốt và không tốt ở điểm nào? Hãy so sánh chi tiết.")
    assert not should_use_simple_rag("Trong PDF, hàm open() có mode nào?", [{"role": "user", "content": ""}])


def test_does_not_route_general_chat_or_multi_question_requests():
    assert not should_use_simple_rag("Xin chào")
    assert not should_use_simple_rag("Theo PDF, toán tử nào? Và nó khác gì với ==?")
