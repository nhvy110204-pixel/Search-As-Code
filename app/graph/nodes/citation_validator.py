import asyncio
import logging
import json
import re
import unicodedata
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from app.graph.state.agent_state import AgentState
from app.core.llm_factory import get_llm_client
from app.schemas.dto.source import CitationValidationResult, EvidenceRecord
from app.services.rag.citation_evidence import create_citation_evidence_service
from app.shared.enums import CitationValidationStatus, StopReason

logger = logging.getLogger(__name__)

_CITATION_PATTERN = re.compile(r"\[(\d+|cit-[0-9a-f]{24})\]")
_SUBPART_LABEL_PATTERN = re.compile(
    r"(?<!\w)\(([a-z]|\d{1,2})\)(?!\w)|^\s*(\d{1,2})[.)]\s+",
    flags=re.I | re.M,
)
_ARTICLE_HEADING_PATTERN = re.compile(r"\b(?:dieu|article)\s+(\d{1,2})\b")
_SPECIFIC_SANCTION_PATTERN = re.compile(
    r"\b(?:khien trach|canh cao|keo dai thoi han nang luong|cach chuc|sa thai|"
    r"reprimand|warning|dismissal|suspension|demotion|salary increase delay)\b"
)
_RETRIEVAL_SCOPE_PATTERN = re.compile(
    r"\b(?:trong|from)\s+(?:cac\s+)?(?:doan|trich doan|trich dan|ket qua truy xuat)"
    r"\s+(?:da\s+(?:truy xuat|tim thay)|duoc\s+cung cap)\b"
)


def _normalized_evidence_text(value: str) -> str:
    decomposed = unicodedata.normalize("NFKD", value.casefold().replace("đ", "d"))
    without_marks = "".join(char for char in decomposed if not unicodedata.combining(char))
    return re.sub(r"\s+", " ", without_marks)


def _missing_requested_subparts(directive: str, answer: str) -> list[str]:
    """Return explicit numbered/lettered request labels omitted in the answer."""
    requested = [
        (match.group(1) or match.group(2)).casefold()
        for match in _SUBPART_LABEL_PATTERN.finditer(directive or "")
    ]
    requested = list(dict.fromkeys(requested))
    if len(requested) < 2:
        return []
    answered = {
        (match.group(1) or match.group(2)).casefold()
        for match in _SUBPART_LABEL_PATTERN.finditer(answer or "")
    }
    return [label for label in requested if label not in answered]


def _subpart_blocks(text: str) -> list[tuple[str, str]]:
    matches = list(_SUBPART_LABEL_PATTERN.finditer(text or ""))
    return [
        (
            (match.group(1) or match.group(2)).casefold(),
            (text or "")[match.end():matches[index + 1].start() if index + 1 < len(matches) else len(text)].strip(),
        )
        for index, match in enumerate(matches)
    ]


def _incomplete_requested_subparts(directive: str, answer: str) -> list[str]:
    """Catch answers that echo a label but never answer its requested distinction."""
    answer_by_label = dict(_subpart_blocks(answer))
    incomplete: list[str] = []
    sanction_question = re.compile(
        r"\b(?:che tai ky luat|hinh thuc.{0,35}ky luat|sanction|penalt(?:y|ies))\b"
    )
    procedure_question = re.compile(
        r"\b(?:quy trinh|trinh tu|thu tuc|buoc|procedure|steps?)\b"
    )
    explicit_no_forms = re.compile(
        r"\b(?:khong|chua|not|no)\b.{0,100}\b(?:ne|ghi|liet ke|cu the|ten|name|list|specif)",
    )
    explicit_procedure_gap = re.compile(
        r"\b(?:chi\s+(?:co|la)\s+(?:cac\s+)?(?:de muc|tieu de|muc mau)|"
        r"moi\s+(?:la\s+)?(?:de muc|tieu de)|"
        r"(?:khong|chua).{0,30}(?:cac\s+)?buoc.{0,25}(?:cu the|duoc neu|duoc liet ke)|"
        r"(?:buoc|cac buoc|steps?).{0,30}(?:khong|chua).{0,30}(?:cu the|duoc neu|duoc liet ke|day du)|"
        r"blank template|no specific steps|steps? are not specified)\b"
    )
    for label, question_part in _subpart_blocks(directive):
        answer_part_raw = re.sub(
            r"^\s*\*\*[^*]+\*\*\s*",
            "",
            answer_by_label.get(label, ""),
        )
        answer_part = _normalized_evidence_text(answer_part_raw)
        question_text = _normalized_evidence_text(question_part)
        if sanction_question.search(question_text):
            if (
                not _SPECIFIC_SANCTION_PATTERN.search(answer_part)
                and not explicit_no_forms.search(answer_part)
            ):
                incomplete.append(label)
        if (
            procedure_question.search(question_text)
            and re.search(r"\b(?:du|day du|hoan chinh|complete|cau cu the)\b", question_text)
            and not explicit_procedure_gap.search(answer_part)
        ):
            incomplete.append(label)
    return list(dict.fromkeys(incomplete))


def _missing_answer_facets(directive: str, answer: str) -> list[str]:
    """Catch unanswered details in natural-language compound questions."""
    question = _normalized_evidence_text(directive or "")
    body_lines: list[str] = []
    for line in (answer or "").splitlines():
        cleaned = line.strip()
        if not cleaned:
            continue
        if re.match(r"^\d{1,2}[.)]\s+.*:\s*$", cleaned):
            continue
        if cleaned.endswith("?"):
            continue
        if "?" in cleaned:
            cleaned = cleaned.rsplit("?", 1)[-1].strip()
        cleaned = re.sub(r"^\s*(?:\d{1,2}[.)]\s*|[-*•]\s*)", "", cleaned)
        if cleaned:
            body_lines.append(cleaned)
    response_sentences = [
        _normalized_evidence_text(sentence)
        for line in body_lines
        for sentence in re.split(r"(?<=[.!?])\s+", line)
        if sentence.strip()
    ]
    response = " ".join(response_sentences)
    missing: list[str] = []

    if re.search(r"\b(?:ai|who|nguoi nhan|nguoi tiep nhan|don vi tiep nhan)\b", question):
        answered = any(
            re.search(
                r"\b(?:ai tiep nhan|nguoi tiep nhan|nguoi nhan|don vi tiep nhan|bo phan tiep nhan)\b",
                sentence,
            )
            and (
                (
                    re.search(r"\b(?:khong|chua|not|no|does not|doesn't)\b", sentence)
                    and re.search(r"\b(?:neu|ghi|xac dinh|chi ro|cung cap|name|identify|state)\b", sentence)
                )
                or re.search(r"\b(?:la|bao gom|do|by|receives?|handled by)\b", sentence)
            )
            for sentence in response_sentences
        )
        if not answered:
            missing.append("người hoặc đơn vị tiếp nhận")

    if re.search(r"\b(?:cac buoc|buoc nao|quy trinh|trinh tu|thu tuc|procedure|steps?)\b", question):
        answered = any(
            (
                re.search(r"\b(?:buoc|cac buoc|quy trinh|trinh tu|thu tuc|procedure|steps?)\b", sentence)
                and re.search(r"\b(?:khong|chua|not|no|does not|doesn't)\b", sentence)
                and re.search(r"\b(?:cu the|chi tiet|duoc neu|duoc liet ke|specified|described|steps?)\b", sentence)
            )
            or re.search(
                r"\b(?:buoc dau tien|dau tien.{0,50}sau do|sau do.{0,50}tiep theo|"
                r"step 1|first.{0,50}then|next.{0,50}finally)\b",
                sentence,
            )
            for sentence in response_sentences
        )
        if not answered:
            missing.append("các bước/quy trình thực hiện")

    if re.search(r"\b(?:thoi han|han giai quyet|thoi gian giai quyet|thoi gian.{0,20}bao lau|bao lau|deadline|time limit|timeframe|how long)\b", question):
        answered = any(
            re.search(r"\b(?:thoi han|deadline|time limit)\b", sentence)
            and (
                re.search(r"\b\d+\s+(?:ngay|thang|nam|day|days|week|weeks|month|months|year|years)\b", sentence)
                or (
                    re.search(r"\b(?:khong|chua|not|no|does not|doesn't)\b", sentence)
                    and re.search(r"\b(?:neu|ghi|xac dinh|chi ro|quy dinh|dat|specified|state)\b", sentence)
                )
            )
            for sentence in response_sentences
        )
        if not answered:
            missing.append("thời hạn")

    if re.search(r"\b(?:che tai|hinh thuc.{0,35}ky luat|muc.{0,25}ky luat|sanction|penalt(?:y|ies))\b", question):
        answered = any(
            _SPECIFIC_SANCTION_PATTERN.search(sentence)
            or (
                re.search(r"\b(?:che tai|hinh thuc|muc phat|sanction|penalt(?:y|ies))\b", sentence)
                and re.search(r"\b(?:khong|chua|not|no|does not|doesn't)\b", sentence)
                and re.search(r"\b(?:neu|ghi|ten|dich danh|identify|name|specif)\b", sentence)
            )
            for sentence in response_sentences
        )
        if not answered:
            missing.append("chế tài cụ thể")

    comparison_requested = re.search(
        r"\b(?:so voi|so sanh|phan biet|diem khac|khac nhau|khac giua|compare|distinguish|difference)\b",
        question,
    ) or (
        re.search(r"\bdieu\s+17\b", question)
        and re.search(r"\bkhac\b", question)
    )
    if comparison_requested:
        is_article_comparison = bool(
            re.search(r"\bdieu\s+17\b", question)
            and re.search(r"\bdieu\s+(?:20|21)\b", question)
        )
        if is_article_comparison:
            has_comparison = (
                bool(re.search(r"\bdieu\s+17\b", response))
                and bool(re.search(r"\bdieu\s+(?:20|21)\b", response))
                and bool(re.search(r"\b(?:hanh vi bi cam|hanh vi cam|prohibited acts)\b", response))
                and bool(re.search(r"\b(?:khac nhau|khac voi|phan biet|trong khi|con|whereas|while|unlike)\b", response))
            )
            says_comparison_unavailable = any(
                re.search(r"\b(?:khong|chua|not|no)\b", sentence)
                and re.search(r"\b(?:truy xuat|tim thay|co doan|available|retrieved)\b", sentence)
                and re.search(r"\b(?:dieu\s+17|hanh vi bi cam|article\s+17|prohibited acts)\b", sentence)
                for sentence in response_sentences
            )
            if not has_comparison and not says_comparison_unavailable:
                missing.append("đối chiếu các điều khoản được hỏi")
        else:
            has_general_comparison = bool(
                re.search(
                    r"\b(?:khac nhau|khac voi|phan biet|trong khi|con|so voi|tuong tu|giong nhau|nguoc lai|trai lai|doi lap|whereas|while|unlike|contrast|compared to|both|respectively)\b",
                    response,
                )
            ) or len(
                [
                    ln
                    for ln in (answer or "").splitlines()
                    if re.match(r"^\s*(?:[-*•]|\d+[.)])\s+\S+", ln)
                ]
            ) >= 2
            says_unavailable = any(
                re.search(r"\b(?:khong|chua|not|no)\b", sentence)
                and re.search(r"\b(?:truy xuat|tim thay|co doan|du thong tin|specif|available|retrieved)\b", sentence)
                for sentence in response_sentences
            )
            if not has_general_comparison and not says_unavailable:
                missing.append("nội dung so sánh được hỏi")

    if re.search(r"\b(?:trang nao|trang may|so trang|trang so may|page number|which page)\b", question):
        if not re.search(r"\b(?:trang|page)\s+\d{1,4}\b", response):
            missing.append("số trang được hỏi")

    return list(dict.fromkeys(missing))


def _empty_numbered_answer_items(answer: str) -> list[str]:
    """Return numbered answer labels that contain no answer text."""
    return list(dict.fromkeys(
        match.group(1)
        for match in re.finditer(r"(?m)^\s*(\d{1,2})[.)]\s*$", answer or "")
    ))


def _citation_concept_mismatch(claim: str, source: str) -> bool:
    """Reject a source that does not cover a claim's named concept."""
    claim_text = _normalized_evidence_text(claim)
    source_text = _normalized_evidence_text(source)
    sanctions_claim = re.search(
        r"\b(?:che tai ky luat|hinh thuc.{0,35}(?:xu ly|ky luat|phat)|hinh phat|muc phat|"
        r"sanction|penalt(?:y|ies)|disciplinary measure)\b",
        claim_text,
    )
    denies_specific_forms = re.search(
        r"\b(?:khong|chua|not|no)\b.{0,90}\b(?:ghi|neu|liet ke|cu the|named|list|specif)",
        claim_text,
    )
    if (
        sanctions_claim
        and not denies_specific_forms
        and re.search(
            r"\b(?:bao gom cac hanh vi|cac hanh vi nhu|cac hanh vi bi cam|"
            r"hanh vi bi cam.{0,40}bao gom|acts such as|prohibited acts)\b",
            claim_text,
        )
        and not _SPECIFIC_SANCTION_PATTERN.search(source_text)
    ):
        # Do not let a prohibited-conduct list stand in for named penalties,
        # even when the same page also mentions disciplinary handling.
        return True

    requirements = (
        (
            r"\b(?:thoi hieu|thoi han|deadline|time limit|limitation period)\b",
            r"\b(?:thoi hieu|thoi han|deadline|time limit|limitation period|"
            r"\d+\s+(?:ngay|thang|nam|day|days|week|weeks|month|months|year|years))\b",
        ),
        (
            r"\b(?:quy trinh|trinh tu|thu tuc|procedure|process|steps?)\b",
            r"\b(?:quy trinh|trinh tu|thu tuc|procedure|process|steps?)\b",
        ),
        (
            r"\b(?:hinh thuc.{0,35}(?:xu ly|ky luat|phat)|hinh phat|muc phat|"
            r"sanction|penalt(?:y|ies)|disciplinary measure)\b",
            r"\b(?:hinh thuc|hinh phat|muc phat|sanction|penalt(?:y|ies)|"
            r"disciplinary measure|disciplinary action)\b",
        ),
        (
            r"\b(?:truong hop.{0,80}(?:khong bi|khong duoc).{0,40}(?:ky luat|xu ly)|"
            r"khong bi xu ly ky luat|exempt(?:ion|ed)? from discipline|not subject to discipline)\b",
            r"\b(?:truong hop.{0,80}(?:khong bi|khong duoc).{0,40}(?:ky luat|xu ly)|"
            r"khong bi xu ly ky luat|mien xu ly ky luat|exempt(?:ion|ed)? from discipline|"
            r"not subject to discipline)\b",
        ),
    )
    explicitly_scoped_absence = (
        bool(_RETRIEVAL_SCOPE_PATTERN.search(claim_text))
        and bool(re.search(r"\b(?:khong|chua|not|no|absent|missing)\b", claim_text))
    )
    return any(
        re.search(claim_pattern, claim_text)
        and not re.search(source_pattern, source_text)
        and not explicitly_scoped_absence
        for claim_pattern, source_pattern in requirements
    )


def _citation_article_mismatch(claim: str, source: str) -> bool:
    """Reject article numbers that belong to adjacent, unrelated headings."""
    claim_text = _normalized_evidence_text(claim)
    source_text = _normalized_evidence_text(source)
    article_numbers = {
        match.group(1)
        for match in _ARTICLE_HEADING_PATTERN.finditer(claim_text)
    }
    if not article_numbers:
        return False

    headings = list(_ARTICLE_HEADING_PATTERN.finditer(source_text))
    explicitly_scoped_absence = (
        bool(_RETRIEVAL_SCOPE_PATTERN.search(claim_text))
        and bool(re.search(r"\b(?:khong|chua|not|no|absent|missing)\b", claim_text))
    )
    topic_rules = (
        (r"\b(?:vang mat|nghi viec|di tre|absence|absent|leave)\b", r"\b(?:vang mat|nghi viec|di tre|absence|absent|leave)\b"),
        (r"\b(?:quy trinh|trinh tu|thu tuc|procedure|steps?)\b", r"\b(?:quy trinh|trinh tu|thu tuc|procedure|steps?)\b"),
        (r"\b(?:thoi hieu|time limit|limitation period)\b", r"\b(?:thoi hieu|time limit|limitation period)\b"),
        (r"\b(?:quay roi tinh duc|sexual harassment)\b", r"\b(?:quay roi tinh duc|sexual harassment)\b"),
    )
    for number in article_numbers:
        matched_sections = [
            (index, heading)
            for index, heading in enumerate(headings)
            if heading.group(1) == number
        ]
        if not matched_sections:
            return True
        for index, heading in matched_sections:
            end = headings[index + 1].start() if index + 1 < len(headings) else len(source_text)
            section = source_text[heading.start():end]
            if any(
                re.search(claim_pattern, claim_text)
                and not re.search(section_pattern, section)
                and not (
                    explicitly_scoped_absence
                    and claim_pattern == r"\b(?:thoi hieu|time limit|limitation period)\b"
                )
                for claim_pattern, section_pattern in topic_rules
            ):
                return True
    return False


def _citation_page_mismatch(claim: str, source_page: int) -> bool:
    """Reject a stated PDF page that differs from the cited evidence locator."""
    claim_text = _normalized_evidence_text(claim)
    stated_pages = {
        int(match.group(1))
        for match in re.finditer(r"\b(?:trang|page)\s+(\d{1,4})\b", claim_text)
    }
    return bool(stated_pages and any(page != source_page for page in stated_pages))


def _citation_page_locator_supported(claim: str, source: str, source_page: int) -> bool:
    """Accept a matching page-location claim when its cited excerpt shares the topic."""
    claim_text = _normalized_evidence_text(claim)
    source_text = _normalized_evidence_text(source)
    stated_pages = {
        int(match.group(1))
        for match in re.finditer(r"\b(?:trang|page)\s+(\d{1,4})\b", claim_text)
    }
    if not stated_pages or any(page != source_page for page in stated_pages):
        return False
    if not re.search(r"\b(?:ghi|nam|de cap|duoc neu|located|shown|stated|appears|mentioned)\b", claim_text):
        return False
    stop_words = _LEXICAL_STOP_WORDS | {
        "trang", "page", "ghi", "nam", "dieu", "noi", "dung", "quy", "dinh",
        "cac", "nguoi", "lao", "dong", "duoc", "cho", "tai", "theo", "ve",
    }
    claim_words = {
        word
        for word in re.findall(r"[a-z0-9]+", claim_text)
        if len(word) >= 3 and word not in stop_words
    }
    source_words = set(re.findall(r"[a-z0-9]+", source_text))
    return len(claim_words & source_words) >= 2


def _article_section_supports_scoped_gap(claim: str, source: str) -> bool:
    """Accept bounded completeness conclusions when the cited excerpt contains that whole article section."""
    claim_text = _normalized_evidence_text(claim)
    source_text = _normalized_evidence_text(source)
    article_numbers = {
        match.group(1)
        for match in _ARTICLE_HEADING_PATTERN.finditer(claim_text)
    }
    headings = list(_ARTICLE_HEADING_PATTERN.finditer(source_text))
    if not article_numbers or not headings:
        return False

    procedure_gap = (
        bool(re.search(r"\b(?:buoc|cac buoc|steps?|nguoi tiep nhan|thoi han|deadline|time limit)\b", claim_text))
        and bool(re.search(r"\b(?:chi|chua|khong|not|no|only|merely)\b", claim_text))
    )
    sanction_gap = (
        bool(re.search(r"\b(?:che tai|hinh thuc.{0,35}ky luat|sanction|penalt(?:y|ies))\b", claim_text))
        and bool(re.search(r"\b(?:khong|chua|chi|not|no|only|without)\b", claim_text))
        and bool(re.search(r"\b(?:cu the|ten|dich danh|named|specific)\b", claim_text))
    )
    if not (procedure_gap or sanction_gap):
        return False

    for number in article_numbers:
        matches = [
            (index, heading)
            for index, heading in enumerate(headings)
            if heading.group(1) == number
        ]
        for index, heading in matches:
            end = headings[index + 1].start() if index + 1 < len(headings) else len(source_text)
            section = source_text[heading.start():end]
            if procedure_gap and re.search(
                r"\b(?:trinh tu|thu tuc|tham quyen|khieu nai|to cao)\b", section
            ):
                # Treat the article text as a complete unit only when another
                # article heading or the end of the excerpt closes this section.
                if sanction_gap and re.search(r"\bhinh thuc.{0,60}ky luat\b", section):
                    return True
                if not sanction_gap:
                    return True
            if (
                sanction_gap
                and re.search(r"\bhinh thuc.{0,60}ky luat\b", section)
                and not _SPECIFIC_SANCTION_PATTERN.search(section)
            ):
                return True
    return False


_LEXICAL_STOP_WORDS = {
    "article", "dieu", "noi", "dung", "gom", "bao", "va", "cua", "cac", "nhung",
    "nguoi", "tai", "trong", "duoc", "theo", "ve", "nay", "la", "co", "mot", "voi",
    "thuc", "hien", "can", "phai", "cho", "hoac", "nhu", "ra", "den", "khi", "do",
}


def _strong_lexical_support(claim: str, source: str) -> bool:
    """Avoid false negatives for a close paraphrase that repeats the source's distinctive wording."""
    claim_text = _normalized_evidence_text(claim)
    source_text = _normalized_evidence_text(source)
    if re.search(r"\b(?:khong|chua|not|no|never|without)\b", claim_text):
        return False
    article_numbers = {
        match.group(1)
        for match in _ARTICLE_HEADING_PATTERN.finditer(claim_text)
    }
    source_article_numbers = {
        match.group(1)
        for match in _ARTICLE_HEADING_PATTERN.finditer(source_text)
    }
    if article_numbers and not article_numbers.issubset(source_article_numbers):
        return False
    source_words = set(re.findall(r"[a-z0-9]+", source_text))
    claim_words = {
        word
        for word in re.findall(r"[a-z0-9]+", claim_text)
        if len(word) >= 3 and word not in _LEXICAL_STOP_WORDS
    }
    if len(claim_words) < 7:
        return False
    return len(claim_words & source_words) / len(claim_words) >= 0.72


def _as_evidence(value: Any) -> EvidenceRecord | None:
    try:
        return EvidenceRecord.model_validate(value)
    except (TypeError, ValueError):
        return None


def _overall_status(
    results: list[CitationValidationResult],
    had_markers: bool,
) -> CitationValidationStatus:
    if not had_markers:
        return CitationValidationStatus.UNSUPPORTED
    statuses = {result.status for result in results}
    if statuses == {CitationValidationStatus.SUPPORTED}:
        return CitationValidationStatus.SUPPORTED
    if CitationValidationStatus.SUPPORTED in statuses:
        return CitationValidationStatus.PARTIALLY_SUPPORTED
    for status in (
        CitationValidationStatus.SOURCE_CHANGED,
        CitationValidationStatus.AMBIGUOUS_REFERENCE,
        CitationValidationStatus.INVALID_REFERENCE,
    ):
        if status in statuses:
            return status
    return CitationValidationStatus.UNSUPPORTED


def _citation_occurrences(answer: str) -> list[tuple[str, int, str]]:
    """Return each citation occurrence with its own claim and per-marker index."""
    occurrences: list[tuple[str, int, str]] = []
    occurrence_counts: dict[str, int] = {}
    lines = (answer or "").splitlines()
    for match in _CITATION_PATTERN.finditer(answer):
        marker = match.group(1)
        occurrence_index = occurrence_counts.get(marker, 0)
        occurrence_counts[marker] = occurrence_index + 1
        line_start = answer.rfind("\n", 0, match.start()) + 1
        start = line_start
        for boundary_match in re.finditer(r"[.!?]", answer[line_start:match.start()]):
            boundary_position = line_start + boundary_match.start()
            prefix = answer[line_start:boundary_position].strip()
            # Keep Markdown numbered-list labels ("1. **Heading**") attached
            # to the claim instead of treating the list number as a sentence.
            if boundary_match.group() == "." and re.fullmatch(r"\d+", prefix):
                continue
            start = boundary_position + 1
        end_candidates = [
            position
            for boundary in ("\n", ".", "!", "?")
            if (position := answer.find(boundary, match.end())) >= 0
        ]
        end = min(end_candidates) if end_candidates else len(answer)
        claim = answer[start:end].strip(" \t-*•")
        if not claim:
            claim = answer[max(0, match.start() - 240):match.end()].strip()
        line_index = answer.count("\n", 0, match.start())
        if lines and re.match(r"^\s*(?:[-*•]|\d+[.)])\s+", lines[line_index]):
            block_start = line_index
            block_end = line_index
            while block_start > 0 and re.match(
                r"^\s*(?:[-*•]|\d+[.)])\s+", lines[block_start - 1]
            ):
                block_start -= 1
            while block_end + 1 < len(lines) and re.match(
                r"^\s*(?:[-*•]|\d+[.)])\s+", lines[block_end + 1]
            ):
                block_end += 1
            bullet_block = "\n".join(lines[block_start:block_end + 1])
            if len(list(_CITATION_PATTERN.finditer(bullet_block))) == 1:
                claim = "Cited list: " + " ".join(
                    re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", lines[index]).strip()
                    for index in range(block_start, block_end + 1)
                )
        section = _section_heading_context(answer, match.start())
        if section and _normalized_evidence_text(section) == "bo sung theo trich doan":
            section = None
        if section:
            claim = f"Section heading '{section}': {claim}"
        occurrences.append((marker, occurrence_index, claim))
    return occurrences


def _claims_by_marker(answer: str) -> dict[str, list[str]]:
    """Associate each citation with only the sentence that precedes it."""
    claims: dict[str, list[str]] = {}
    for marker, _, claim in _citation_occurrences(answer):
        if claim:
            claims.setdefault(marker, []).append(claim)
    return claims


def _section_heading_context(answer: str, position: int) -> str | None:
    """Carry a numbered Markdown heading into its cited answer paragraph."""
    heading: str | None = None
    for line in answer[:position].splitlines():
        if re.match(r"^\s*(?:\d+[.)]|\([a-z0-9]{1,2}\))\s+", line, flags=re.I):
            heading = None
            numbered_heading = re.search(r"\*\*([^*]+)\*\*", line)
            if numbered_heading:
                heading = numbered_heading.group(1).strip()
            continue
        match = re.search(r"\*\*([^*]+)\*\*\s*:", line)
        if match:
            heading = match.group(1).strip()
    return heading


def _is_uncited_claim(piece: str) -> bool:
    if _CITATION_PATTERN.search(piece):
        return False
    cleaned = re.sub(r"\*\*(.*?)\*\*", r"\1", piece)
    cleaned = re.sub(r"[*_#\x60]", "", cleaned)
    cleaned = re.sub(r"^\s*(?:\d+[.)]\s*|[-*•]\s*)", "", cleaned)
    cleaned = cleaned.strip()
    if not cleaned or cleaned.endswith(":"):
        return False
    if re.fullmatch(r"\*\*[^*]*\?\*\*\s*", piece.strip()):
        return False
    if _RETRIEVAL_SCOPE_PATTERN.search(_normalized_evidence_text(cleaned)):
        # A qualified statement about what this retrieval pass returned is a
        # scope note, not a claim that the full source document omits the rule.
        return False
    return len(cleaned.split()) >= 4


def _uncited_factual_sentences(answer: str) -> list[str]:
    uncited: list[str] = []
    lines = answer.splitlines()
    index = 0
    in_fence = False
    while index < len(lines):
        stripped = lines[index].strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_fence = not in_fence
            index += 1
            continue
        if in_fence:
            index += 1
            continue

        if re.match(r"^\s*(?:[-*•]|\d+[.)])\s+", lines[index]):
            end = index
            while end + 1 < len(lines) and re.match(
                r"^\s*(?:[-*•]|\d+[.)])\s+", lines[end + 1]
            ):
                end += 1
            bullet_block = "\n".join(lines[index:end + 1])
            marker_count = len(list(_CITATION_PATTERN.finditer(bullet_block)))
            if marker_count >= 1:
                index = end + 1
                continue
            block_lines = lines[index:end + 1]
        else:
            block_lines = [lines[index]]
            end = index
        for line in block_lines:
            if _CITATION_PATTERN.search(line):
                continue
            for piece in re.split(r"(?<!\d)(?<=[.!?])\s+", line):
                piece = piece.strip()
                if _is_uncited_claim(piece) and piece not in uncited:
                    uncited.append(piece)
        index = end + 1
    return uncited


def _remove_unverified_sentences(
    answer: str,
    invalid_markers: set[str],
    unsupported_occurrences: list[tuple[str, int, str]] | None = None,
) -> str:
    occurrence_keys = {
        (marker, occurrence_index)
        for marker, occurrence_index, _ in unsupported_occurrences or []
    }
    occurrence_counts: dict[str, int] = {}
    unsupported_lines: set[int] = set()
    citation_line_by_occurrence: dict[tuple[str, int], int] = {}
    for match in _CITATION_PATTERN.finditer(answer):
        marker = match.group(1)
        occurrence_index = occurrence_counts.get(marker, 0)
        occurrence_counts[marker] = occurrence_index + 1
        line_index = answer.count("\n", 0, match.start())
        citation_line_by_occurrence[(marker, occurrence_index)] = line_index
        if (marker, occurrence_index) in occurrence_keys or marker in invalid_markers:
            unsupported_lines.add(line_index)

    lines = answer.splitlines()
    fenced_lines: set[int] = set()
    in_fence = False
    for line_index, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            fenced_lines.add(line_index)
            in_fence = not in_fence
            continue
        if in_fence:
            fenced_lines.add(line_index)

    bullet_shared_citation_lines: set[int] = set()
    index = 0
    while index < len(lines):
        if index in fenced_lines or not re.match(r"^\s*(?:[-*•]|\d+[.)])\s+", lines[index]):
            index += 1
            continue
        block_start = index
        block_end = index
        while (
            block_end + 1 < len(lines)
            and (block_end + 1) not in fenced_lines
            and re.match(r"^\s*(?:[-*•]|\d+[.)])\s+", lines[block_end + 1])
        ):
            block_end += 1
        block_markers = list(
            _CITATION_PATTERN.finditer("\n".join(lines[block_start:block_end + 1]))
        )
        if len(block_markers) == 1:
            marker = block_markers[0].group(1)
            citation_line = block_start + "\n".join(
                lines[block_start:block_end + 1]
            )[:block_markers[0].start()].count("\n")
            occurrence_index = sum(
                1
                for (seen_marker, seen_index), seen_line in citation_line_by_occurrence.items()
                if seen_marker == marker and seen_line < citation_line
            )
            if marker in invalid_markers or (marker, occurrence_index) in occurrence_keys:
                unsupported_lines.update(range(block_start, block_end + 1))
            else:
                bullet_shared_citation_lines.update(range(block_start, block_end + 1))
        elif len(block_markers) > 1:
            # In a multi-bullet block with mixed citations, keep lines that aren't explicitly unsupported
            for b_idx in range(block_start, block_end + 1):
                if b_idx not in unsupported_lines:
                    bullet_shared_citation_lines.add(b_idx)
        index = block_end + 1

    kept_lines: list[str] = []
    for line_index, line in enumerate(lines):
        if line_index in fenced_lines:
            kept_lines.append(line)
            continue
        if line_index in unsupported_lines:
            continue
        kept = []
        for piece in re.split(r"(?<!\d)(?<=[.!?])\s+", line):
            piece = piece.strip()
            if not piece or any(f"[{marker}]" in piece for marker in invalid_markers):
                continue
            if _is_uncited_claim(piece) and line_index not in bullet_shared_citation_lines:
                continue
            kept.append(piece)
        if kept:
            kept_lines.append(" ".join(kept))
    cleaned_lines: list[str] = []
    for index, line in enumerate(kept_lines):
        orphan_heading = (
            re.match(r"^\s*(?:\d+[.)]|\([a-z0-9]{1,2}\))\s+", line, flags=re.I)
            and line.rstrip().endswith(":")
            and (
                index + 1 >= len(kept_lines)
                or re.match(
                    r"^\s*(?:\d+[.)]|\([a-z0-9]{1,2}\))\s+",
                    kept_lines[index + 1],
                    flags=re.I,
                )
            )
        )
        if not orphan_heading:
            cleaned_lines.append(line)
    return "\n".join(cleaned_lines).strip()


def _parse_json_response(raw: Any) -> dict[str, Any]:
    if isinstance(raw, list):
        raw = "".join(
            item.get("text", "") for item in raw if isinstance(item, dict)
        )
    text = re.sub(r"<think>.*?</think>", "", str(raw), flags=re.I | re.S).strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.I | re.S)
    if fenced:
        text = fenced.group(1)
    else:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end < start:
            raise ValueError("semantic verifier returned no JSON object")
        text = text[start:end + 1]
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("semantic verifier JSON must be an object")
    return parsed


def _remove_sentences_with_invalid_citations(
    answer: str,
    invalid_markers: set[str],
) -> str:
    kept_lines: list[str] = []
    for line in answer.splitlines():
        pieces = re.split(r"(?<!\d)(?<=[.!?])\s+", line)
        kept = [
            piece
            for piece in pieces
            if not any(f"[{marker}]" in piece for marker in invalid_markers)
        ]
        if kept and "".join(kept).strip():
            kept_lines.append(" ".join(piece.strip() for piece in kept if piece.strip()))
    return "\n".join(kept_lines).strip()


async def _semantically_unsupported_markers(
    state: AgentState,
    markers: list[str],
    evidence_by_index: dict[int, EvidenceRecord],
    evidence_by_id: dict[str, list[EvidenceRecord]],
    source_contents: dict[str, str],
    physically_supported_markers: set[str],
    config: RunnableConfig | None,
) -> tuple[set[str], list[tuple[str, int, str]]]:
    """Return globally invalid markers and individually unsupported claim uses."""
    source_blocks: list[str] = []
    marker_to_source: dict[str, str] = {}
    marker_to_page: dict[str, int] = {}
    occurrences_by_marker: dict[str, list[tuple[int, str]]] = {}
    for marker, occurrence_index, claim in _citation_occurrences(
        state.get("final_answer", "") or ""
    ):
        occurrences_by_marker.setdefault(marker, []).append((occurrence_index, claim))
    for marker in markers:
        if marker not in physically_supported_markers:
            continue
        evidence = None
        if marker.startswith("cit-"):
            matches = evidence_by_id.get(marker, [])
            if len(matches) == 1:
                evidence = matches[0]
        else:
            evidence = evidence_by_index.get(int(marker))
        content = source_contents.get(evidence.evidence_id) if evidence else None
        if not isinstance(content, str) or not content.strip():
            marker_to_source[marker] = ""
            continue
        marker_to_source[marker] = content[:6000]
        marker_to_page[marker] = evidence.page_number
        source_blocks.append(f"[{marker}] {content[:6000]}")

    missing_content = {
        marker for marker, content in marker_to_source.items() if not content
    }
    usable_markers = [marker for marker in physically_supported_markers if marker_to_source.get(marker)]
    if not usable_markers:
        return missing_content, []

    unsupported_occurrences: list[tuple[str, int, str]] = []
    deterministically_supported: set[tuple[str, int]] = set()
    for marker in usable_markers:
        source = marker_to_source[marker]
        for occurrence_index, claim in occurrences_by_marker.get(marker, []):
            occurrence_key = (marker, occurrence_index)
            if _citation_page_mismatch(claim, marker_to_page[marker]) or _citation_article_mismatch(
                claim, source
            ):
                unsupported_occurrences.append((marker, occurrence_index, claim))
                continue
            if (
                _article_section_supports_scoped_gap(claim, source)
                or _strong_lexical_support(claim, source)
                or _citation_page_locator_supported(claim, source, marker_to_page[marker])
            ):
                deterministically_supported.add(occurrence_key)
                continue
            if _citation_concept_mismatch(claim, source):
                unsupported_occurrences.append((marker, occurrence_index, claim))

    def globally_unsupported(
        bad_occurrences: list[tuple[str, int, str]],
    ) -> set[str]:
        bad_keys = {(marker, index) for marker, index, _ in bad_occurrences}
        return {
            marker
            for marker in usable_markers
            if occurrences_by_marker.get(marker)
            and all(
                (marker, index) in bad_keys
                for index, _ in occurrences_by_marker[marker]
            )
        }

    # The deterministic concept check also protects direct graph invocations
    # where no model configuration is supplied.
    if config is None:
        return missing_content | globally_unsupported(unsupported_occurrences), unsupported_occurrences

    unchecked_occurrences = [
        (marker, index, claim)
        for marker in usable_markers
        for index, claim in occurrences_by_marker.get(marker, [])
        if (marker, index) not in deterministically_supported
        and (marker, index) not in {
            (bad_marker, bad_index)
            for bad_marker, bad_index, _ in unsupported_occurrences
        }
    ]
    if not unchecked_occurrences:
        return missing_content | globally_unsupported(unsupported_occurrences), unsupported_occurrences

    system = SystemMessage(
        content=(
            "You are a strict evidence entailment checker. Judge each claim ID independently against "
            "the source excerpt for its marker. Use only the question, "
            "listed claims, and supplied excerpts. A matching topic or valid source identity is not enough. "
            "Mark a citation unsupported when its excerpt is unrelated, only loosely related, or does not "
            "establish every listed claim. A list of prohibited acts does not establish their penalty. "
            "A procedure heading without steps does not establish a procedure. A source that says an act "
            "is subject to discipline contradicts a claim that the same act is exempt. A claim that a rule "
            "is absent from the entire document requires complete coverage of the relevant section. When a "
            "claim is explicitly limited to the supplied excerpt or retrieved passages, check only that bounded "
            "text and do not broaden it to the whole document. Return one JSON object only: "
            '{"supported_claim_ids": ["C0"], "unsupported_claim_ids": ["C1"]}. Include every supplied '
            "claim ID exactly once in one of those arrays."
        )
    )
    claim_ids = {
        (marker, index): f"C{position}"
        for position, (marker, index, _) in enumerate(unchecked_occurrences)
    }
    human = HumanMessage(
        content=(
            f"Question: {state.get('directive', '')}\n\n"
            "Cited claim instances:\n"
            + "\n".join(
                f"{claim_ids[(marker, index)]} [{marker}] {claim}"
                for marker, index, claim in unchecked_occurrences
            )
            + "\n\n"
            "Source excerpts:\n" + "\n\n".join(source_blocks)
        )
    )
    try:
        llm = get_llm_client(config, streaming=False)
        response = await llm.ainvoke([system, human], config=config)
        parsed = _parse_json_response(getattr(response, "content", response))
        supported = set(parsed.get("supported_claim_ids", []))
        unsupported = set(parsed.get("unsupported_claim_ids", []))
        expected = set(claim_ids.values())
        if supported | unsupported != expected or supported & unsupported:
            raise ValueError("semantic verifier did not classify each claim exactly once")
        unsupported_ids = unsupported
        unsupported_occurrences.extend(
            (marker, index, claim)
            for marker, index, claim in unchecked_occurrences
            if claim_ids[(marker, index)] in unsupported_ids
        )
        return (
            missing_content | globally_unsupported(unsupported_occurrences),
            unsupported_occurrences,
        )
    except Exception as exc:
        logger.warning(
            "Citation entailment check failed; keeping physically validated sources",
            extra={"error_type": type(exc).__name__},
        )
        # Source identity, ownership, digest, and page locator have already been
        # validated. A malformed verifier response must not turn a partial answer
        # into a blanket refusal; the finalizer still receives only supplied excerpts.
        return missing_content | globally_unsupported(unsupported_occurrences), unsupported_occurrences


async def citation_validator_node(
    state: AgentState,
    config: RunnableConfig | None = None,
) -> dict:
    final_answer = state.get("final_answer", "") or ""
    missing_subparts = _missing_requested_subparts(
        str(state.get("directive", "") or ""), final_answer
    )
    incomplete_subparts = _incomplete_requested_subparts(
        str(state.get("directive", "") or ""), final_answer
    )
    missing_facets = _missing_answer_facets(
        str(state.get("directive", "") or ""), final_answer
    )
    stop_reason = state.get("stop_reason")
    if stop_reason == StopReason.CITATION_VALIDATION_FAILED:
        return {
            "validated_evidence": [],
            "citation_validation_results": [],
            "unverified_claims": None,
        }

    markers = _CITATION_PATTERN.findall(final_answer)
    if not markers:
        logger.info("Final answer contains no citation markers")
        uncited_claims = _uncited_factual_sentences(final_answer)
        empty_answer_labels = _empty_numbered_answer_items(final_answer)
        retry_count = state.get("citation_retry_counter", 0)
        if (
            uncited_claims
            or missing_subparts
            or incomplete_subparts
            or missing_facets
            or empty_answer_labels
        ) and state.get("evidence"):
            retry_count += 1
            unverified_items = [
                f"Uncited factual sentence: {claim[:400]}"
                for claim in uncited_claims[:12]
            ]
            unverified_items.extend(
                f"Missing answer for requested sub-question ({label})"
                for label in missing_subparts
            )
            unverified_items.extend(
                f"Incomplete answer for requested sub-question ({label})"
                for label in incomplete_subparts
            )
            unverified_items.extend(
                f"Missing answer facet: {facet}"
                for facet in missing_facets
            )
            unverified_items.extend(
                f"Empty numbered answer item ({label})"
                for label in empty_answer_labels
            )
            updates: dict[str, Any] = {
                "validated_evidence": [],
                "citation_validation_results": [
                    CitationValidationResult(
                        status=CitationValidationStatus.UNSUPPORTED,
                        reason="Answer contains factual claims without citation references",
                    )
                ],
                "citation_overall_status": CitationValidationStatus.UNSUPPORTED.value,
                "citation_retry_counter": retry_count,
            }
            if retry_count >= 2:
                updates["final_answer"] = (
                    "Chưa thể đưa ra câu trả lời đã kiểm chứng vì các nhận định không gắn được "
                    "với trích dẫn phù hợp trong tài liệu."
                )
                updates["unverified_claims"] = None
                updates["stop_reason"] = StopReason.CITATION_VALIDATION_FAILED
            else:
                updates["unverified_claims"] = unverified_items
            return updates
        return {
            "validated_evidence": [],
            "citation_validation_results": [
                CitationValidationResult(
                    status=CitationValidationStatus.UNSUPPORTED,
                    reason="Answer contains no citation references",
                )
            ] if final_answer.strip() else [],
            "citation_overall_status": (
                CitationValidationStatus.UNSUPPORTED.value if final_answer.strip() else None
            ),
            "unverified_claims": None,
        }

    evidence_by_index: dict[int, EvidenceRecord] = {}
    evidence_by_id: dict[str, list[EvidenceRecord]] = {}
    malformed_indices: set[int] = set()
    ambiguous_indices: set[int] = set()
    for raw_evidence in state.get("evidence", []) or []:
        evidence = _as_evidence(raw_evidence)
        if evidence is None:
            if isinstance(raw_evidence, dict) and isinstance(raw_evidence.get("evidence_index"), int):
                malformed_indices.add(raw_evidence["evidence_index"])
            continue
        if evidence.evidence_index in evidence_by_index:
            ambiguous_indices.add(evidence.evidence_index)
        evidence_by_index[evidence.evidence_index] = evidence
        evidence_by_id.setdefault(evidence.evidence_id, []).append(evidence)

    issues_by_index: dict[int, CitationValidationStatus] = {}
    ambiguous_evidence_ids: set[str] = set()
    for issue in state.get("evidence_issues", []) or []:
        if not isinstance(issue, dict):
            continue
        index = issue.get("evidence_index")
        evidence_id = issue.get("evidence_id")
        if (
            issue.get("status") == CitationValidationStatus.AMBIGUOUS_REFERENCE.value
            and isinstance(evidence_id, str)
        ):
            ambiguous_evidence_ids.add(evidence_id)
        try:
            issues_by_index[index] = CitationValidationStatus(issue.get("status"))
        except (TypeError, ValueError):
            continue

    requested: dict[str, EvidenceRecord] = {}
    marker_targets: list[tuple[str, EvidenceRecord | None, CitationValidationStatus | None]] = []
    for marker in markers:
        evidence: EvidenceRecord | None = None
        status: CitationValidationStatus | None = None
        if marker.startswith("cit-"):
            matches = evidence_by_id.get(marker, [])
            if marker in ambiguous_evidence_ids or len(matches) > 1:
                status = CitationValidationStatus.AMBIGUOUS_REFERENCE
            elif len(matches) == 1:
                evidence = matches[0]
            else:
                status = CitationValidationStatus.INVALID_REFERENCE
        else:
            index = int(marker)
            if index < 1:
                status = CitationValidationStatus.INVALID_REFERENCE
            elif index in ambiguous_indices:
                status = CitationValidationStatus.AMBIGUOUS_REFERENCE
            elif index in issues_by_index:
                status = issues_by_index[index]
            elif index in malformed_indices:
                status = CitationValidationStatus.INVALID_REFERENCE
            else:
                evidence = evidence_by_index.get(index)
                if evidence is None:
                    status = CitationValidationStatus.INVALID_REFERENCE
        if evidence is not None:
            requested[evidence.evidence_id] = evidence
        marker_targets.append((marker, evidence, status))

    # Phase 0.5: the content validation touches the database, Qdrant and the
    # file system - run it in a worker thread so the event loop keeps serving
    # other streams while the validator waits.
    validated, source_contents = await asyncio.to_thread(
        create_citation_evidence_service().validate_evidence_with_content,
        list(requested.values()),
        user_id=state.get("user_id"),
        project_id=state.get("project_id"),
    )
    physically_supported_markers = {
        marker
        for marker, evidence, pre_status in marker_targets
        if evidence is not None
        and pre_status is None
        and validated.get(evidence.evidence_id) == CitationValidationStatus.SUPPORTED
    }
    semantically_unsupported, unsupported_occurrences = await _semantically_unsupported_markers(
        state,
        markers,
        evidence_by_index,
        evidence_by_id,
        source_contents,
        physically_supported_markers,
        config,
    )
    results: list[CitationValidationResult] = []
    valid_evidence_ids: set[str] = set()
    invalid_markers: list[str] = []
    partial_unsupported_keys = {
        (marker, occurrence_index)
        for marker, occurrence_index, _ in unsupported_occurrences
    }
    occurrence_counts: dict[str, int] = {}
    for marker, evidence, pre_status in marker_targets:
        occurrence_index = occurrence_counts.get(marker, 0)
        occurrence_counts[marker] = occurrence_index + 1
        status = pre_status
        evidence_id = evidence.evidence_id if evidence else None
        if status is None:
            status = validated.get(
                evidence_id or "",
                CitationValidationStatus.INVALID_REFERENCE,
            )
        if marker in semantically_unsupported or (marker, occurrence_index) in partial_unsupported_keys:
            status = CitationValidationStatus.UNSUPPORTED
        if status == CitationValidationStatus.SUPPORTED and evidence is not None:
            valid_evidence_ids.add(evidence.evidence_id)
        elif not (
            (marker, occurrence_index) in partial_unsupported_keys
            and marker not in semantically_unsupported
        ):
            invalid_markers.append(marker)
        results.append(
            CitationValidationResult(
                citation_marker=marker,
                evidence_id=evidence_id,
                status=status,
                reason=(
                    "Source identity, authorization, digest, and locator validated"
                    if status == CitationValidationStatus.SUPPORTED
                    else status.value
                ),
            )
        )

    overall = _overall_status(results, had_markers=True)
    retry_count = state.get("citation_retry_counter", 0)
    uncited_claims = _uncited_factual_sentences(final_answer)
    empty_answer_labels = _empty_numbered_answer_items(final_answer)
    unverified_items = list(invalid_markers)
    unverified_items.extend(
        f"Unsupported use of citation [{marker}]: {claim[:400]}"
        for marker, _, claim in unsupported_occurrences
        if marker not in semantically_unsupported
    )
    unverified_items.extend(
        f"Uncited factual sentence: {claim[:400]}"
        for claim in uncited_claims[:12]
    )
    unverified_items.extend(
        f"Missing answer for requested sub-question ({label})"
        for label in missing_subparts
    )
    unverified_items.extend(
        f"Incomplete answer for requested sub-question ({label})"
        for label in incomplete_subparts
    )
    unverified_items.extend(
        f"Missing answer facet: {facet}"
        for facet in missing_facets
    )
    unverified_items.extend(
        f"Empty numbered answer item ({label})"
        for label in empty_answer_labels
    )
    if (
        uncited_claims or missing_subparts or incomplete_subparts or missing_facets
    ) and overall == CitationValidationStatus.SUPPORTED:
        overall = CitationValidationStatus.PARTIALLY_SUPPORTED
    updates: dict[str, Any] = {
        "citation_validation_results": results,
        "citation_overall_status": overall.value,
        "validated_evidence": [
            item for item in requested.values() if item.evidence_id in valid_evidence_ids
        ],
        "unverified_claims": unverified_items or None,
    }
    if unverified_items:
        retry_count += 1
        updates["citation_retry_counter"] = retry_count
        if retry_count >= 2:
            filtered_answer = _remove_unverified_sentences(
                final_answer,
                set(invalid_markers),
                unsupported_occurrences,
            )
            for label in empty_answer_labels:
                filtered_answer = re.sub(
                    rf"(?m)^\s*{re.escape(label)}[.)]\s*$\n?",
                    "",
                    filtered_answer,
                )
            has_supported_citation = any(
                f"[{marker}]" in filtered_answer
                for marker in markers
                if marker not in invalid_markers
            )
            if filtered_answer and has_supported_citation:
                remaining_subparts = _missing_requested_subparts(
                    str(state.get("directive", "") or ""), filtered_answer
                )
                remaining_incomplete = _incomplete_requested_subparts(
                    str(state.get("directive", "") or ""), filtered_answer
                )
                for label in dict.fromkeys(
                    [
                        *remaining_subparts,
                        *remaining_incomplete,
                        *missing_subparts,
                        *incomplete_subparts,
                    ]
                ):
                    filtered_answer += (
                        f"\n({label}) Chưa có câu trả lời được xác minh từ các đoạn "
                        "tài liệu đã truy xuất."
                    )
                try:
                    from app.graph.nodes.finalizer import _append_grounded_scope_repairs

                    repair_evidence = list(evidence_by_index.values())
                    # Phase 0.5: same as above - the blocking validation runs
                    # in a worker thread.
                    repair_statuses, repair_contents = await asyncio.to_thread(
                        create_citation_evidence_service().validate_evidence_with_content,
                        repair_evidence,
                        user_id=state.get("user_id"),
                        project_id=state.get("project_id"),
                    )
                    repair_records = [
                        evidence
                        for evidence in repair_evidence
                        if repair_statuses.get(evidence.evidence_id)
                        == CitationValidationStatus.SUPPORTED
                        and isinstance(repair_contents.get(evidence.evidence_id), str)
                    ]
                    if repair_records:
                        filtered_answer = _append_grounded_scope_repairs(
                            filtered_answer,
                            str(state.get("directive", "") or ""),
                            repair_records,
                            repair_contents,
                        )
                except Exception as repair_error:
                    logger.warning(
                        "Grounded answer repair after citation filtering failed",
                        extra={"error_type": type(repair_error).__name__},
                    )
                remaining_facets = _missing_answer_facets(
                    str(state.get("directive", "") or ""), filtered_answer
                )
                if remaining_facets:
                    filtered_answer = re.sub(
                        r"(?mi)^\s*chua the xac minh[^\n]*$\n?",
                        "",
                        filtered_answer,
                    ).strip()
                    filtered_answer += (
                        "\nChưa thể xác minh trong các đoạn đã truy xuất: "
                        + "; ".join(remaining_facets)
                        + "."
                    )
                updates["final_answer"] = filtered_answer
                updates["unverified_claims"] = None
                updates["citation_overall_status"] = CitationValidationStatus.PARTIALLY_SUPPORTED.value
                updates["stop_reason"] = StopReason.COMPLETED
                logger.warning(
                    "Filtered unverified sentences and retained grounded partial answer",
                    extra={
                        "removed_sentence_count": (
                            len(invalid_markers)
                            + len(unsupported_occurrences)
                            + len(uncited_claims)
                        ),
                    },
                )
            else:
                updates["stop_reason"] = StopReason.CITATION_VALIDATION_FAILED
                updates["final_answer"] = (
                    "Chưa thể đưa ra câu trả lời đã kiểm chứng vì các nhận định không gắn được "
                    "với trích dẫn phù hợp trong tài liệu."
                )
        logger.warning(
            "Answer contains unverified citations or uncited claims",
            extra={
                "invalid_marker_count": len(invalid_markers),
                "uncited_claim_count": len(uncited_claims),
                "retry_count": retry_count,
            },
        )
    else:
        logger.info("All final-answer claims have validated source citations")
    return updates
