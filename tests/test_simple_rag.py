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


def test_exhaustive_document_scans_stay_on_agent_path():
    exhaustive_vi = [
        "Tài liệu có tất cả bao nhiêu chương?",
        "Liệt kê từng chương của tài liệu.",
        "Tài liệu có những chương nào?",
        "Theo cả hai tài liệu, quy định nghỉ phép khác nhau thế nào?",
        "Trong các tài liệu, có tất cả bao nhiêu điều về nghỉ phép?",
        "Cho tôi mục lục toàn văn của văn bản này.",
        "Kiểm kê toàn bộ các mục trong tài liệu.",
    ]
    for question in exhaustive_vi:
        assert not should_use_simple_rag(question), question
    # Exhaustive questions stay on SaC even mid-conversation.
    assert not should_use_simple_rag(
        "Tài liệu có tất cả bao nhiêu chương?",
        [{"role": "user", "content": "hãy đọc quy chế nghỉ phép"}],
    )
    exhaustive_en = [
        "How many chapters does the document have?",
        "List all sections in the document.",
        "What chapters are in the document?",
        "Across both documents, how is leave handled?",
        "Give me an outline of the whole document.",
    ]
    for question in exhaustive_en:
        assert not should_use_simple_rag(question), question


def test_single_fact_questions_stay_on_simple_path():
    single_facts = [
        "Nghỉ phép năm được mấy ngày trong một năm?",
        "Theo quy chế, nghỉ phép năm là bao nhiêu ngày?",
        "Phụ cấp ăn trưa là bao nhiêu tiền mỗi ngày?",
        "How many days of annual leave are there in the document?",
        "What is the lunch allowance according to the document?",
    ]
    for question in single_facts:
        assert should_use_simple_rag(question), question


def test_does_not_route_general_chat_or_multi_question_requests():
    assert not should_use_simple_rag("Xin chào")
    assert not should_use_simple_rag("Theo PDF, toán tử nào? Và nó khác gì với ==?")
