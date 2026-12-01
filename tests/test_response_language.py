from app.guardrails.alignment import build_proactive_refusal
from app.shared.language import detect_response_language, response_language_instruction


def test_detects_vietnamese_even_with_technical_terms():
    assert detect_response_language(
        "python tốt ở điểm nào so với các ngôn ngữ lập trình khác?"
    ) == "vi"


def test_detects_ascii_vietnamese():
    assert detect_response_language("cho toi biet list va tuple khac nhau the nao") == "vi"


def test_english_query_uses_english_scope():
    assert detect_response_language("What are Python's main strengths?") == "en"


def test_vietnamese_refusal_is_short_and_localized():
    refusal = build_proactive_refusal(["Python Programming.pdf"], "vi")
    assert "chưa tìm thấy đủ thông tin" in refusal
    assert "Python Programming.pdf" in refusal
    assert "What was checked" not in refusal


def test_language_instruction_is_explicit():
    assert "hoàn toàn bằng tiếng Việt" in response_language_instruction("vi")
