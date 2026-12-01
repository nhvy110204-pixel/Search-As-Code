from __future__ import annotations

import re


_VIETNAMESE_DIACRITICS = re.compile(r"[\u0102\u0103\u0110\u0111\u0128\u0129\u0168\u0169\u01A0\u01A1\u01AF\u01B0\u1EA0-\u1EF9]")
_WORD = re.compile(r"[a-zA-Z]+")
_VIETNAMESE_WORDS = {
    "anh", "ban", "bao", "biet", "cac", "can", "cho", "co", "cua", "duoc",
    "gi", "giup", "hay", "khong", "ko", "la", "nao", "nay", "neu", "nhu",
    "noi", "sao", "the", "theo", "toi", "trang", "trong", "tra", "loi",
    "tai", "lieu", "va", "ve", "voi", "xin", "y", "mot", "nhieu", "dung",
}


def detect_response_language(text: str) -> str:
    """Return a stable language scope for prompts and cache isolation."""
    lowered = (text or "").lower()
    if re.search(r"(?:tiếng\s+việt|vietnamese|trả\s+lời\s+bằng\s+việt)", lowered):
        return "vi"
    if re.search(r"(?:tiếng\s+anh|in\s+english|answer\s+in\s+english|respond\s+in\s+english)", lowered):
        return "en"
    if _VIETNAMESE_DIACRITICS.search(lowered):
        return "vi"
    words = _WORD.findall(lowered)
    vietnamese_hits = sum(word in _VIETNAMESE_WORDS for word in words)
    if vietnamese_hits >= 2 or (vietnamese_hits == 1 and len(words) <= 5):
        return "vi"
    return "en"


def response_language_instruction(language: str) -> str:
    if language == "vi":
        return (
            "Trả lời hoàn toàn bằng tiếng Việt vì câu hỏi hiện tại được viết bằng tiếng Việt. "
            "Giữ thuật ngữ kỹ thuật tiếng Anh trong ngoặc khi cần; không chuyển sang tiếng Anh.\n"
        )
    return (
        "Answer in English because the current question is in English, unless the user explicitly asks for another language.\n"
    )
