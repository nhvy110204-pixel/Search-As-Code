"""Conservative routing for single fact questions that do not need an agent plan."""

from __future__ import annotations

import re

_COMPLEXITY_CUES = re.compile(
    r"\b(compare|comparison|analy[sz]e|evaluate|explain in detail|step by step|"
    r"summari[sz]e|write|create|generate|implement|debug|plan|pros and cons)\b|"
    r"(so sánh|đối chiếu|phân tích|đánh giá|chi tiết|từng bước|tóm tắt|viết|tạo|lập trình|"
    r"sửa lỗi|ưu và nhược điểm|nhiều khía cạnh)|"
    r"\b(?:chạy|thực thi|run)\s+(?:thử\s+)?(?:chương trình|code|mã|script)\b",
    re.IGNORECASE,
)
_DOCUMENT_CUES = re.compile(
    r"\b(according to|based on|in the (document|pdf|file|book)|from the (document|pdf|file))\b|"
    r"(theo|dựa trên|trong|từ)\s+(tài liệu|pdf|file|sách|mẫu|nội quy|quy định|văn bản|hợp đồng|chính sách|hướng dẫn)|"
    r"trong\s+[^?\n]{1,120}\.(?:pdf|docx?|txt)\b",
    re.IGNORECASE,
)
_SINGLE_FACT_CUES = re.compile(
    r"\b(what is|what are|what does|which|when|where|who|how many|how much|define)\b|"
    r"(là gì|là những gì|cái nào|điều gì|nào\??|bao nhiêu|bao lâu|khi nào|ở đâu|ai\??|"
    r"dùng gì|sử dụng gì|thêm gì|mấy\s+(?:giờ|phút|ngày|tuần|tháng|năm|tiếng)|"
    r"như thế nào|thế nào|tại sao|làm gì|dùng để làm gì|"
    r"có .{1,80} không\??|\bgì\b)",
    re.IGNORECASE,
)
_MULTI_PART_CUES = re.compile(
    r"\b(?:lần lượt|từng\s+(?:ý|phần|câu hỏi|mục)|mỗi\s+(?:ý|phần|mục)|"
    r"các\s+(?:câu hỏi|mục)\s+sau|answer\s+each|each\s+of\s+the\s+following|"
    r"for\s+each\s+(?:point|part|item)|in\s+order|respectively)\b|"
    r"(?:^|\s)(?:\([a-z0-9]{1,2}\)|\d{1,2}[.)])(?=\s|$)",
    re.IGNORECASE | re.MULTILINE,
)
# Exhaustive whole-document scans: counting/listing every chapter, section
# or article (or comparing across documents) needs the agent's planning and
# multi-pass retrieval; the direct top-k path would silently miss entries.
_EXHAUSTIVE_CUES = re.compile(
    r"\bbao nhiêu\s+(?:chương|mục|điều|phần|trang|bài)\b|"
    r"\btất cả\s+(?:bao nhiêu\s+)?(?:chương|mục|điều|phần|trang|các chương|các mục|các điều|các phần)\b|"
    r"\btổng số\s+(?:chương|mục|điều|phần|trang)\b|"
    r"\btoàn bộ\s+(?:tài liệu|văn bản|nội dung|chương|mục|điều)\b|"
    r"\bliệt kê\s+(?:tất cả|toàn bộ|từng|mọi|đầy đủ)\b|"
    r"\bcó những\b[^?\n]{1,80}\b(?:chương|mục|điều|phần|trang)\b|"
    r"\b(?:theo cả hai|trong cả hai|cả hai)\s+(?:tài liệu|văn bản)\b|"
    r"\btrong\s+(?:các|tất cả các)\s+tài liệu\b|"
    r"\b(?:kiểm kê|đếm\s+(?:tất cả|toàn bộ|số))\b|"
    r"\b(?:outline|sơ đồ toàn văn|cấu trúc toàn (?:văn|bộ)|mục lục toàn văn)\b|"
    r"\bhow many\s+(?:chapters?|sections?|articles?|parts?|pages?)\b|"
    r"\blist\s+(?:all|every|each)\b|"
    r"\bwhat\s+(?:chapters?|sections?|articles?)\b[^?\n]{1,80}\b(?:in|does|contains?)\b|"
    r"\b(?:across|in both|both|all|every)\b[^?\n]{0,30}\bdocuments\b|"
    r"\bin all documents?\b|"
    r"\b(?:whole|entire|full)\s+document\b|"
    r"\boutline\b[^?\n]{0,30}\bdocument\b",
    re.IGNORECASE,
)
# Questions that depend on prior turns (anaphora or continuation markers).
# These keep the agent path even when short, because the direct retriever
# only sees this turn's text as its search query.
_FOLLOWUP_CUES = re.compile(
    r"^(còn|vậy|thế thì|nó|đó|ấy|họ|chúng)\b|"
    r"\b(ở trên|phía trên|vừa rồi|điều\s+(?:đó|ấy)|phần\s+(?:đó|ấy)|nội dung\s+(?:đó|ấy)|cái\s+(?:đó|ấy))\b",
    re.IGNORECASE,
)


def should_use_simple_rag(question: str, history: list[dict] | None = None) -> bool:
    """Route short, self-contained factual questions to the direct path.

    Route when the question carries a document cue or a single-fact cue
    (either suffices) and none of the exclusions apply: complexity cues,
    multi-part structure, multiple questions, overlong text, or a
    follow-up that depends on prior turns. History alone no longer blocks
    routing — only questions that actually refer back to it do.
    """
    text = " ".join((question or "").split())
    if not text or len(text) > 320 or _COMPLEXITY_CUES.search(text):
        return False
    # Keep explicit multi-part requests on SaC: they need facet planning,
    # parallel retrieval, and per-claim evidence validation.
    if _MULTI_PART_CUES.search(text) or text.count(";") >= 2:
        return False
    # Whole-document inventories and cross-document comparisons stay on SaC.
    if _EXHAUSTIVE_CUES.search(text):
        return False
    if text.count("?") > 1 or text.count("？") > 1:
        return False
    if history and (_FOLLOWUP_CUES.search(text) or len(text) < 30):
        # Short questions in an ongoing conversation usually continue it;
        # their retrieval query would lose the referent on the direct path.
        return False
    return bool(_DOCUMENT_CUES.search(text) or _SINGLE_FACT_CUES.search(text))
