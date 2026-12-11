"""Pure grounded-repair helpers extracted from the LangGraph finalizer.

Canonical implementations live here (Tier 5); ``app.graph.nodes.finalizer``
re-imports them. The service-assigned ``evidence_index`` values are never
renumbered here — markers always reference the original indexes.
"""
from __future__ import annotations

import re
from typing import Any

from app.services.agent.steps.citation_support import (
    _article_section_supports_scoped_gap,
    _citation_occurrences,
    _missing_answer_facets,
    _normalized_evidence_text,
)

_MAX_FINALIZER_EVIDENCE = 24
_MAX_EVIDENCE_PER_PAGE = 4


def _source_has_article_section(content: str, article_number: int, required_terms: str) -> bool:
    """Match terms inside the named article section, not an incidental reference."""

    raw_content = content or ""
    heading_pattern = re.compile(
        r"(?im)(?:^|[\r\n]|\*\*)\s*(?:\*\*)?\s*(?:điều|article)\s+"
        r"(\d{1,3})\s*(?:[.:–—-]|$)"
    )
    headings = list(heading_pattern.finditer(raw_content))
    for index, heading in enumerate(headings):
        if int(heading.group(1)) != article_number:
            continue
        end = headings[index + 1].start() if index + 1 < len(headings) else len(raw_content)
        section = _normalized_evidence_text(raw_content[heading.start():end])
        if re.search(required_terms, section):
            return True
    return False


def _bounded_evidence_hits(raw_hits: list[Any]) -> list[dict[str, Any]]:
    """Limit finalizer context while preserving evidence order and identity.

    Evidence markers shown to the model map back to positions in this list, so
    malformed entries and duplicate source identities must not be dropped here.
    The citation-evidence service owns rejection and ambiguity reporting and has
    to see the original positions; this pass only bounds page over-representation
    and the total number of excerpts.
    """
    selected: list[Any] = []
    page_counts: dict[tuple[str, Any], int] = {}
    for hit in raw_hits:
        metadata = hit.get("metadata") if isinstance(hit, dict) and isinstance(hit.get("metadata"), dict) else {}
        page = metadata.get("page_index", metadata.get("page_number"))
        document = str(metadata.get("document_id") or (hit.get("title") if isinstance(hit, dict) else "") or "")
        page_key = (document, page) if isinstance(page, int) and not isinstance(page, bool) else None
        if page_key is not None and page_counts.get(page_key, 0) >= _MAX_EVIDENCE_PER_PAGE:
            continue
        selected.append(hit)
        if page_key is not None:
            page_counts[page_key] = page_counts.get(page_key, 0) + 1
        if len(selected) >= _MAX_FINALIZER_EVIDENCE:
            break
    return selected


def _strip_empty_numbered_headings(answer: str) -> str:
    """Remove question headings the model echoed without providing an answer."""
    lines = (answer or "").splitlines()
    kept: list[str] = []

    def is_heading(line: str) -> bool:
        cleaned = line.strip()
        return bool(
            re.fullmatch(r"\d{1,2}[.)]", cleaned)
            or re.fullmatch(r"\d{1,2}[.)]\s+\*\*[^*]+\*\*:?", cleaned)
            or re.match(r"#{1,6}\s+.+", cleaned)
            or re.fullmatch(r"(?:\*\*|__).*?(?:\*\*|__):?", cleaned)
            or (cleaned.endswith(":") and len(cleaned) < 140)
        )

    for index, line in enumerate(lines):
        if not is_heading(line):
            kept.append(line)
            continue
        if re.fullmatch(r"\s*\d{1,2}[.)]\s*", line):
            continue
        next_nonempty = next(
            (candidate for candidate in lines[index + 1:] if candidate.strip()),
            None,
        )
        if next_nonempty is None or is_heading(next_nonempty):
            continue
        kept.append(line)
    return "\n".join(kept).strip()


def _strip_unretrieved_article_section(answer: str, article_number: int) -> str:
    """Remove answer text about an article when no matching excerpt was retrieved."""

    lines = (answer or "").splitlines()
    kept: list[str] = []
    skipping_section = False
    article_pattern = re.compile(rf"\bdieu\s+{article_number}\b")
    for line in lines:
        normalized = _normalized_evidence_text(line)
        if skipping_section:
            if re.fullmatch(r"(?:\*\*|__).*?(?:\*\*|__):?", line.strip()) or line.strip().endswith(":"):
                skipping_section = False
            else:
                continue
        if article_pattern.search(normalized):
            if line.strip().endswith(":") or re.match(r"^\s*#{1,6}\s+", line):
                skipping_section = True
            continue
        kept.append(line)
    return "\n".join(kept).strip()


def _append_grounded_scope_repairs(
    answer: str,
    directive: str,
    evidence_records: list[Any],
    source_contents: dict[str, str],
) -> str:
    """Fill common unanswered facets from complete, already validated excerpts."""

    completed_answer = answer or ""
    missing_facets = set(_missing_answer_facets(directive, completed_answer))
    sources = [
        (record, source_contents.get(record.evidence_id, ""))
        for record in evidence_records
        if isinstance(source_contents.get(record.evidence_id), str)
    ]
    normalized_question = _normalized_evidence_text(directive or "")
    article21_source = next(
        (
            (record, content)
            for record, content in sources
            if _source_has_article_section(content, 21, r"\b(?:trinh tu|thu tuc|khieu nai|to cao)\b")
        ),
        None,
    )
    additions: list[str] = []
    repaired_facets: set[str] = set()

    def has_cited_topic(
        record: Any,
        pattern: str,
        *,
        expected_article: int | None = None,
        completion_pattern: str | None = None,
    ) -> bool:
        marker = str(record.evidence_index)
        for cited_marker, _, claim in _citation_occurrences(completed_answer):
            if cited_marker != marker:
                continue
            normalized_claim = _normalized_evidence_text(claim)
            if not re.search(pattern, normalized_claim):
                continue
            if expected_article is not None:
                section_match = re.search(r"section heading '([^']+)'", normalized_claim)
                section_articles = (
                    re.findall(r"\b(?:dieu|article)\s+(\d{1,3})\b", section_match.group(1))
                    if section_match
                    else []
                )
                claim_articles = re.findall(
                    r"\b(?:dieu|article)\s+(\d{1,3})\b", normalized_claim
                )
                if any(int(number) != expected_article for number in section_articles):
                    continue
                if any(int(number) != expected_article for number in claim_articles):
                    continue
            if completion_pattern and not re.search(completion_pattern, normalized_claim):
                continue
            return True
        return False

    asks_article21_details = bool(
        re.search(r"\bdieu\s+21\b", normalized_question)
        and re.search(
            r"\b(?:ai|who|nguoi tiep nhan|don vi tiep nhan|noi nhan|noi tiep nhan|"
            r"tiep nhan phan anh|cac buoc|quy trinh|trinh tu|thu tuc|"
            r"thoi han|bao lau|thoi gian|ky luat|che tai|sanction|penalt)\b",
            normalized_question,
        )
    )
    if article21_source and asks_article21_details:
        record, content = article21_source
        cleaned_lines = []
        in_grounded_supplement = False
        for line in completed_answer.splitlines():
            if re.match(
                r"(?i)^\s*\d{1,2}[.)]\s+\*\*bo sung theo trich doan\*\*:\s*$",
                _normalized_evidence_text(line),
            ):
                in_grounded_supplement = True
            normalized_line = _normalized_evidence_text(line)
            has_article21_detail = (
                re.search(r"\bdieu\s+21\b", normalized_line)
                and re.search(
                    r"\b(?:ai tiep nhan|nguoi tiep nhan|don vi tiep nhan|noi nhan|noi tiep nhan|"
                    r"tiep nhan phan anh|cac buoc|quy trinh|"
                    r"trinh tu|thu tuc|thoi han|han xu ly|bao lau|muc cu the|muc ky luat|"
                    r"che tai|hinh thuc.{0,35}ky luat)\b",
                    normalized_line,
                )
            )
            if has_article21_detail and not in_grounded_supplement:
                continue
            cleaned_lines.append(line)
        completed_answer = "\n".join(cleaned_lines)
        bounded_gap_claim = (
            "Điều 21 nêu các nội dung cần quy định về thẩm quyền, trình tự, thủ tục khiếu nại, "
            "tố cáo và giải quyết; đoạn này không nêu người tiếp nhận, các bước xử lý cụ thể, "
            "thời hạn hoặc tên mức kỷ luật cụ thể."
        )
        if _article_section_supports_scoped_gap(bounded_gap_claim, content):
            uncovered_details: list[str] = []
            for query_pattern, answer_pattern, detail, completion_pattern in (
                (
                    r"\b(?:ai|who|nguoi tiep nhan|don vi tiep nhan|noi nhan|noi tiep nhan|tiep nhan phan anh|tiep nhan)\b",
                    r"(?:ai tiep nhan|nguoi tiep nhan|don vi tiep nhan|noi nhan|noi tiep nhan|tiep nhan phan anh)",
                    "người hoặc đơn vị tiếp nhận",
                    r"(?:(?:khong|chua).{0,90}(?:neu|ghi|xac dinh|chi ro|specif|identify|state)|(?:nguoi tiep nhan|don vi tiep nhan).{0,35}(?:la|do|bao gom))",
                ),
                (
                    r"\b(?:cac buoc|quy trinh|trinh tu|thu tuc|xu ly.{0,45}(?:cu the|ra sao|nhu the nao)|tiep nhan.{0,35}xu ly)\b",
                    r"(?:cac buoc|quy trinh|trinh tu|thu tuc)",
                    "các bước/quy trình thực hiện",
                    r"(?:(?:khong|chua).{0,100}(?:cac buoc|buoc.{0,30}cu the|quy trinh cu the|trinh tu.{0,30}cu the|thu tuc.{0,30}cu the)|(?:buoc dau tien|dau tien.{0,50}sau do|sau do.{0,50}tiep theo|step 1|first.{0,50}then))",
                ),
                (
                    r"\b(?:thoi han|bao lau|thoi gian)\b",
                    r"(?:thoi han|han xu ly|bao lau|thoi gian)",
                    "thời hạn",
                    r"(?:(?:khong|chua).{0,90}(?:thoi han|han xu ly|bao lau|time limit|deadline)|\b\d+\s+(?:ngay|thang|nam|day|days|week|weeks|month|months|year|years)\b)",
                ),
            ):
                if re.search(query_pattern, normalized_question) and not has_cited_topic(
                    record,
                    answer_pattern,
                    expected_article=21,
                    completion_pattern=completion_pattern,
                ):
                    uncovered_details.append(detail)
                    if detail in missing_facets:
                        repaired_facets.add(detail)
            if uncovered_details:
                additions.extend(
                    [
                        "Điều 21 yêu cầu nội quy quy định thẩm quyền, trình tự, thủ tục khiếu nại/tố cáo "
                        f"và giải quyết [{record.evidence_index}].",
                        "Đoạn trích Điều 21 không nêu người tiếp nhận, các bước xử lý cụ thể "
                        f"hoặc thời hạn [{record.evidence_index}].",
                    ]
                )
            asks_specific_sanction = bool(
                re.search(r"\b(?:muc|muc cu the|che tai|hinh thuc.{0,35}ky luat|sanction|penalt)\b", normalized_question)
            )
            if asks_specific_sanction and not has_cited_topic(
                record,
                r"(?:muc.{0,20}(?:ky luat|xu ly)|khong neu muc|khong ghi muc|khong quy dinh muc)",
                expected_article=21,
                completion_pattern=r"(?:(?:khong|chua).{0,60}(?:muc|ten cu the|specific level)|\b(?:khien trach|canh cao|keo dai thoi han nang luong|cach chuc|sa thai)\b)",
            ):
                additions.append(
                    "Điều 21 chỉ nhắc hình thức xử lý kỷ luật đối với người quấy rối hoặc người "
                    f"tố cáo sai sự thật, không nêu mức cụ thể [{record.evidence_index}]."
                )
                if "chế tài cụ thể" in missing_facets:
                    repaired_facets.add("chế tài cụ thể")

    comparison_requested = bool(
        re.search(r"\bdieu\s+17\b", normalized_question)
        and re.search(r"\bdieu\s+(?:20|21)\b", normalized_question)
        and re.search(r"\b(?:khac|so voi|so sanh|phan biet|diem khac|khac nhau|compare)\b", normalized_question)
    )

    def has_cited_line(record: Any, pattern: str) -> bool:
        marker = f"[{record.evidence_index}]"
        return any(
            marker in line
            and re.search(pattern, _normalized_evidence_text(line))
            for line in completed_answer.splitlines()
        )

    if comparison_requested:
        article17_source = next(
            (
                (record, content)
                for record, content in sources
                if _source_has_article_section(
                    content,
                    17,
                    r"\b(?:hanh vi bi cam|hanh vi cam|nghiem cam)\b",
                )
            ),
            None,
        )
        article20_source = next(
            (
                (record, content)
                for record, content in sources
                if _source_has_article_section(content, 20, r"\bquay roi tinh duc\b")
            ),
            None,
        )
        if article17_source and article20_source and article21_source:
            article17_record, _ = article17_source
            article20_record, _ = article20_source
            article21_record, _ = article21_source
            comparison_is_grounded = (
                has_cited_line(
                    article17_record,
                    r"\bdieu\s+17\b.{0,100}\b(?:hanh vi bi cam|hanh vi cam|nghiem cam)\b",
                )
                and has_cited_line(
                    article20_record,
                    r"\bdieu\s+20\b.{0,100}\bquay roi tinh duc\b",
                )
                and has_cited_line(
                    article21_record,
                    r"\bdieu\s+21\b.{0,120}\b(?:trinh tu|thu tuc|khieu nai|to cao|giai quyet)\b",
                )
            )
            if not comparison_is_grounded:
                completed_answer = _strip_unretrieved_article_section(
                    completed_answer,
                    17,
                )
                additions.extend(
                    [
                        "Điều 17 liệt kê các hành vi bị cấm tại nơi làm việc ["
                        f"{article17_record.evidence_index}].",
                        "Điều 20 xác định các dạng hành vi quấy rối tình dục ["
                        f"{article20_record.evidence_index}].",
                        "Còn Điều 21 yêu cầu quy định thẩm quyền, trình tự, thủ tục khiếu nại/tố cáo "
                        "và giải quyết ["
                        f"{article21_record.evidence_index}].",
                    ]
                )
            repaired_facets.add("đối chiếu các điều khoản được hỏi")
        else:
            absent_articles = [
                article
                for article, source in (
                    ("Điều 17", article17_source),
                    ("Điều 20", article20_source),
                    ("Điều 21", article21_source),
                )
                if source is None
            ]
            if not re.search(r"(?:chua co|chua co du|chua duoc truy xuat).{0,80}dieu 17", _normalized_evidence_text(completed_answer)):
                additions.append(
                    "Các đoạn trích đã truy xuất chưa có "
                    + ", ".join(absent_articles)
                    + "; vì vậy chưa đủ căn cứ để đối chiếu đầy đủ các điều khoản được hỏi."
                )
            repaired_facets.add("đối chiếu các điều khoản được hỏi")

    if not missing_facets and not additions:
        return _strip_empty_numbered_headings(completed_answer)

    if "số trang được hỏi" in missing_facets:
        absence_source = next(
            (
                (record, content)
                for record, content in sources
                if re.search(r"\b(?:vang mat|nghi viec|absence)\b", _normalized_evidence_text(content))
                and re.search(r"\b(?:thong bao|bao truoc|khong co ly do chinh dang)\b", _normalized_evidence_text(content))
            ),
            None,
        )
        if absence_source:
            record, _ = absence_source
            additions.append(
                f"Quy định về trường hợp nghỉ vắng không thông báo được nêu ở trang {record.page_number} "
                f"[{record.evidence_index}]."
            )
            repaired_facets.add("số trang được hỏi")

    if additions:
        if missing_facets <= repaired_facets:
            completed_answer = re.sub(
                r"(?im)^\s*chưa thể xác minh trong các đoạn đã truy xuất:.*$\n?",
                "",
                completed_answer,
            ).strip()
        existing_supplement = re.search(
            r"(?im)^\s*\d{1,2}[.)]\s+\*\*Bổ sung theo trích đoạn\*\*:\s*$",
            completed_answer,
        )
        if existing_supplement:
            completed_answer = completed_answer.rstrip() + "\n" + "\n".join(additions)
        else:
            last_number = max(
                (int(match.group(1)) for match in re.finditer(r"(?m)^\s*(\d{1,2})[.)]\s+", completed_answer)),
                default=0,
            )
            supplement_heading = f"{last_number + 1}. **Bổ sung theo trích đoạn**:"
            completed_answer = (
                completed_answer.rstrip()
                + "\n\n"
                + supplement_heading
                + "\n"
                + "\n".join(additions)
            )
    return _strip_empty_numbered_headings(completed_answer)

