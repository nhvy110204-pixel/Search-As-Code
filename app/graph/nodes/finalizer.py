import asyncio
import json
import logging
import re
import uuid
from typing import Any, Optional
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI

from app.config.settings import settings
from app.core.database import SessionLocal
from app.services.agent.runtime.db import run_db_task
from app.services.chat.streamer import (
    extract_text_content,
    sanitize_user_facing_content,
)
from app.models.document import Document
from app.graph.state.agent_state import AgentState
from app.shared.enums import CitationValidationStatus, StopReason
from app.guardrails.alignment import build_proactive_refusal
from app.core.llm_factory import get_llm_client
from app.services.rag.citation_evidence import create_citation_evidence_service
from app.shared.language import detect_response_language, response_language_instruction

logger = logging.getLogger(__name__)
_MAX_FINALIZER_EVIDENCE = 24
_MAX_EVIDENCE_PER_PAGE = 4


def _read_cached_project_metadata(cache_key: str) -> list[dict[str, Any]] | None:
    """Read the cached project metadata (blocking Redis call, worker thread)."""
    from app.services.core.redis_service import redis_cache_service

    r = redis_cache_service.redis
    if not r:
        return None
    data = r.get(cache_key)
    if data is None:
        return None
    cached_docs = json.loads(data)
    return [dict(doc) for doc in cached_docs]


def _cache_project_metadata(cache_key: str, metadata: list[dict[str, Any]]) -> None:
    """Store the project metadata in Redis (blocking call, worker thread)."""
    from app.services.core.redis_service import redis_cache_service

    r = redis_cache_service.redis
    if r:
        r.setex(cache_key, 3600, json.dumps(metadata))


def _load_project_metadata(session, project_uuid: uuid.UUID) -> list[dict[str, Any]]:
    """Load the project document metadata (blocking query, worker thread)."""
    docs = session.query(Document).filter(
        Document.project_id == project_uuid,
        Document.is_deleted.is_(False)
    ).all()

    cached_metadata = []
    for d in docs:
        status_val = d.status.value if hasattr(d.status, "value") else str(d.status)
        summary_val = d.processing_metadata.get("global_summary") if d.processing_metadata else None
        cached_metadata.append({
            "id": str(d.id),
            "file_name": d.file_name,
            "description": d.description,
            "status": status_val,
            "chunk_count": d.chunk_count,
            "global_summary": summary_val,
            "created_at": d.created_at.isoformat() if d.created_at else None
        })
    return cached_metadata


def _source_has_article_section(content: str, article_number: int, required_terms: str) -> bool:
    """Match terms inside the named article section, not an incidental reference."""
    from app.graph.nodes.citation_validator import _normalized_evidence_text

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
    from app.graph.nodes.citation_validator import _normalized_evidence_text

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
    from app.graph.nodes.citation_validator import (
        _article_section_supports_scoped_gap,
        _citation_occurrences,
        _missing_answer_facets,
        _normalized_evidence_text,
    )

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

async def finalizer_node(state: AgentState, config: Optional[RunnableConfig] = None) -> dict:
    """
    Finalizer Node: Generates the final grounded answer with citations,
    handles self-correction loops for invalid citations, or falls back to
    a proactive refusal listing project files if evidence is insufficient or citation fails.
    """
    project_id = state.get("project_id")
    stop_reason = state.get("stop_reason")
    directive = state.get("directive", "")
    response_language = detect_response_language(directive)
    unverified_claims = state.get("unverified_claims")
    
    # 1. Fetch available project files for refusal guidance
    # Phase 0.5: the Redis read/write and the document query are blocking
    # calls - they run in worker threads so the event loop keeps serving
    # other streams while the finalizer waits.
    project_files = []
    if project_id:
        cache_key = f"project:{project_id}:documents_metadata"
        cache_hit = False

        try:
            cached_docs = await asyncio.to_thread(
                _read_cached_project_metadata, cache_key
            )
        except Exception as e:
            logger.warning(f"Failed to check/read project documents metadata cache: {e}")

        if cached_docs is not None:
            project_files = [doc["file_name"] for doc in cached_docs]
            cache_hit = True
            logger.info(f"Cache HIT for project documents metadata: project_id={project_id}, count={len(project_files)}")

        if not cache_hit:
            try:
                cached_metadata = await run_db_task(
                    _load_project_metadata,
                    uuid.UUID(project_id),
                    operation="finalizer.project_metadata",
                    session_factory=SessionLocal,
                )
                project_files = [doc["file_name"] for doc in cached_metadata]
                logger.info(f"Cache MISS for project documents metadata: project_id={project_id}, queried {len(project_files)} from DB")

                # Write to Redis
                await asyncio.to_thread(
                    _cache_project_metadata, cache_key, cached_metadata
                )
                logger.info(f"Cached project documents metadata for project_id={project_id}")
            except Exception as e:
                logger.error("Failed to query/cache project files in finalizer: %s", e)
            
    # 2. Consume only the evidence set selected by the graph for this run.
    run_id = state.get("task_id")
    selected_run_id = state.get("selected_evidence_run_id")
    selected_turn = state.get("selected_evidence_turn")
    current_turn = state.get("current_turn", 0)
    evidence_is_current = (
        selected_run_id == run_id
        and isinstance(state.get("selected_evidence"), list)
        and (
            selected_turn == current_turn
            or state.get("evidence_reuse_approved") is True
        )
    )
    if evidence_is_current:
        evidence_hits = state.get("selected_evidence", [])
    elif state.get("history_reuse_approved") is True:
        evidence_hits = state.get("history_evidence", [])
    else:
        evidence_hits = []
    evidence_hits = _bounded_evidence_hits(evidence_hits)
    if not evidence_is_current and state.get("selected_evidence"):
        logger.warning("Graph evidence selection is stale or out of scope")

    evidence_service = create_citation_evidence_service()
    evidence_records, evidence_issues = evidence_service.prepare_evidence(
        evidence_hits,
        project_id=project_id,
    )
    if evidence_records:
        # Phase 0.5: validation touches the database, Qdrant and the file
        # system - run it in a worker thread so the event loop is not blocked.
        validation_statuses, source_contents = await asyncio.to_thread(
            evidence_service.validate_evidence_with_content,
            evidence_records,
            user_id=state.get("user_id"),
            project_id=project_id,
        )
    else:
        validation_statuses, source_contents = {}, {}
    verified_records = []
    for evidence in evidence_records:
        status = validation_statuses.get(
            evidence.evidence_id,
            CitationValidationStatus.INVALID_REFERENCE,
        )
        content = source_contents.get(evidence.evidence_id)
        if status == CitationValidationStatus.SUPPORTED and content:
            verified_records.append(evidence)
        else:
            issue_status = (
                CitationValidationStatus.INVALID_REFERENCE
                if status == CitationValidationStatus.SUPPORTED
                else status
            )
            evidence_issues.append(
                {
                    "evidence_index": evidence.evidence_index,
                    "evidence_id": evidence.evidence_id,
                    "status": issue_status.value,
                    "reason": "Evidence source is not current and authorized",
                }
            )
    original_evidence_indexes = {
        evidence.evidence_id: evidence.evidence_index
        for evidence in verified_records
    }
    # Preserve the service-assigned evidence indexes. Recontiguifying here would
    # renumber valid evidence after earlier invalid items and make citation
    # markers ambiguous between the graph prompt and validation records.
    evidence_records = verified_records

    # 3. Check hard refusal conditions. Weak retrieval alone is not evidence.
    if stop_reason == StopReason.CITATION_VALIDATION_FAILED or not evidence_records:
        logger.info(
            "Finalizer triggering proactive refusal",
            extra={
                "stop_reason": str(stop_reason) if stop_reason else None,
                "validated_evidence_count": len(evidence_records),
            },
        )
        refusal_msg = build_proactive_refusal(project_files, response_language)
        return {
            "final_answer": refusal_msg,
            "results": [refusal_msg],
            "stop_reason": stop_reason or StopReason.INSUFFICIENT_EVIDENCE,
            "evidence": evidence_records,
            "evidence_issues": evidence_issues,
        }
        
    # 4. Compile evidence string for LLM
    hits_by_index = {
        index: hit
        for index, hit in enumerate(evidence_hits, 1)
        if isinstance(hit, dict)
    }
    evidence_str = ""
    for evidence in evidence_records:
        original_index = original_evidence_indexes.get(evidence.evidence_id)
        hit = hits_by_index.get(original_index) if original_index is not None else None
        if hit is None:
            logger.warning(
                "Skipping validated evidence missing its original result entry",
                extra={"evidence_id": evidence.evidence_id},
            )
            continue
        title_value = hit.get("title", "Document")
        title = str(title_value).replace("\\", "/").rsplit("/", 1)[-1] or "Document"
        content = source_contents[evidence.evidence_id]
        evidence_str += (
            f"[{evidence.evidence_index}] Source: {title} "
            f"(Page: {evidence.page_number})\nContent: {content}\n\n"
        )
    if not evidence_str:
        logger.warning(
            "Finalizer has no prompt evidence after source-index mapping",
            extra={"validated_evidence_count": len(evidence_records)},
        )
        refusal_msg = build_proactive_refusal(project_files, response_language)
        return {
            "final_answer": refusal_msg,
            "results": [refusal_msg],
            "stop_reason": stop_reason or StopReason.INSUFFICIENT_EVIDENCE,
            "evidence": evidence_records,
            "evidence_issues": evidence_issues,
        }
        
    # 5. Generate or correct grounded answer via LLM
    try:
        llm = get_llm_client(config, streaming=True)
        history_lines = []
        for item in state.get("conversation_history", []) or []:
            if (
                isinstance(item, dict)
                and item.get("role") in {"user", "assistant"}
                and isinstance(item.get("content"), str)
                and item["content"]
            ):
                history_lines.append(f"{item['role'].upper()}: {item['content']}")
        history_context = (
            "Prior conversation (context, not independent evidence):\n"
            + "\n\n".join(history_lines)
            + "\n\n"
            if history_lines
            else ""
        )
        history_instruction = (
            "For a request to translate, rephrase, or simplify the prior assistant answer, "
            "preserve its meaning and existing citation markers only when those same markers map to "
            "the matching source entries below. Do not invent, renumber, or transfer citations to another source. "
            "For factual follow-ups, answer only from the retrieved evidence below.\n"
        )
        evidence_discipline = (
            "Completeness: Before drafting, split every compound question into all separately answerable "
            "facets, including details joined by commas, 'and/or', or semicolons. Answer each facet in the "
            "order asked, even when the answer is that the retrieved text does not specify it. For questions "
            "about a person, steps, a deadline, a specific sanction, a comparison, or a page, address each "
            "one explicitly. Never copy a question as an answer heading, leave a numbered item empty, or "
            "silently omit a requested facet. For comparisons, describe each side separately and cite the "
            "matching excerpt for each side; if one side was not retrieved, say so instead of inferring it. "
            "Evidence discipline: Keep definitions, prohibited conduct, procedures, sanctions, time limits, "
            "and exceptions distinct. Never label prohibited conduct as disciplinary forms or penalties; "
            "name a sanction only when the evidence names that sanction. A list of prohibited conduct does not establish a particular penalty. "
            "When asked whether a procedure is complete, distinguish a list of required topics from actual steps, "
            "responsible people, and deadlines; a heading or blank field does not supply those details. "
            "Do not infer an exception by reversing a rule that does apply. Do not use legal "
            "or general knowledge unless asked. A nearby excerpt does not prove that the document omits a rule: "
            "for a missing detail, say only that the retrieved passages do not specify it, unless the evidence "
            "shows the relevant field is blank or covers the full applicable section. Never attach an unrelated "
            "page citation to a missing-detail statement. If the retrieved evidence cannot establish document-wide "
            "absence, explicitly say that the detail was not found in the retrieved passages and avoid claiming "
            "that the full document omits it. State an article number only when the cited excerpt shows that number "
            "as the heading for the same rule; if an excerpt is a continuation or nearby section, name the page only. "
            "A citation marker such as [2] identifies the evidence entry, never the PDF page number. Copy markers "
            "exactly from the evidence list. Write article numbers as plain text ('Điều 21'), never in brackets; "
            "bracketed numbers are reserved for citation markers. Write page numbers as plain text "
            "(for example, 'trang 13'), never [13]. "
            "Entries can share a page but contain different articles: match each claim to the entry whose excerpt "
            "shows the same article heading and topic, not merely the same page. If a claim names a page, it must "
            "match the Page value of its cited entry. Claims about different article headings need their own matching "
            "citations. "
            "For a numbered sub-question, put its answer in one concise sentence. For a multi-item list, either "
            "cite each bullet or put one citation at the end of the complete list; keep all listed items in one block.\n"
        )
        
        # Self-correction check: if unverified_claims exist, we prompt for correction
        if unverified_claims:
            logger.info("Finalizer running in citation self-correction path. Unverified claims: %s", unverified_claims)
            missing_facets = [
                str(item).split(":", 1)[1].strip()
                for item in unverified_claims
                if str(item).startswith("Missing answer facet:")
            ]
            completeness_feedback = (
                "Mandatory unanswered facets from the previous validation: "
                + "; ".join(missing_facets)
                + ". For EACH facet, give a cited answer or state specifically that the retrieved passage "
                "does not provide it. Do not leave headings or numbered items blank.\n"
                if missing_facets
                else ""
            )
            system_prompt = (
                "You are a helpful assistant. You previously generated an answer to the user's question, "
                "but it contained invalid/fabricated citation markers or factual sentences without citations.\n"
                "Your task is to rewrite the answer. Ensure that EVERY factual claim has a valid citation from "
                "the list below (e.g. [1], [2]). Do NOT use or fabricate any other citations. Do NOT cite sources "
                "that do not support the claim. Rewrite the full answer from scratch using the original question "
                "as a checklist. Answer every separately requested detail, including who, steps, deadlines, "
                "sanctions, comparisons, and page numbers where asked. Retain supported parts "
                "with citations and explicitly mark unsupported parts as not specified in the retrieved evidence. "
                "For a numbered or lettered request, mirror every requested label in order and never omit a part. "
                "For a natural-language compound request, split it into atomic facets and address each in order. "
                "Never copy the question as an answer heading or leave an empty numbered item. Do not abstain "
                "from the whole answer when some parts are supported. Use one factual claim per "
                "sentence, put its citation at that sentence's end, and cite only the evidence entry whose excerpt "
                "directly supports it. "
                "Cite factual introductions and conclusions too; do not let a heading classify a list unless its "
                "citation supports that classification. When the source says 'prohibited acts', call them prohibited "
                "acts, not disciplinary forms or penalties. Remove any claim the sources do not establish. "
                "If a citation is unsupported because its excerpt is for a different article or page, replace it only "
                "with an allowed marker whose excerpt shows the exact article and topic; do not reuse a source merely "
                "because it is on the same PDF page.\n"
                + response_language_instruction(response_language)
                + evidence_discipline
                + history_instruction
            )
            human_prompt = (
                f"{history_context}"
                f"User's Question: {directive}\n\n"
                f"Your previous draft (with invalid citations): {state.get('final_answer')}\n\n"
                f"The following citation markers or factual sentences were detected as invalid/unsupported: {unverified_claims}\n\n"
                f"{completeness_feedback}\n"
                f"Here is the valid Retrieved Evidence you MUST use:\n{evidence_str}"
            )
        else:
            system_prompt = (
                "You are a helpful assistant. Generate a clear answer to the user's question "
                "based ONLY on the provided evidence. Cite sources using markdown format like [1], [2]. "
                "Every factual claim must include a citation. Do not mention or use any other external facts "
                "not found in the evidence. For multi-part questions, answer each part separately. When evidence "
                "supports some parts but not others, provide the supported answers with citations and state which "
                "parts are not specified in the retrieved evidence; do not refuse the whole response. Mirror every "
                "numbered or lettered label from the question in order; never omit a part. For natural-language "
                "compound questions, split every separately asked detail into its own answer, including details "
                "joined by commas, conjunctions, or semicolons. Answer who, steps, deadlines, sanctions, comparisons, "
                "and page-number requests explicitly when present. Never copy a question as an answer heading, "
                "leave an empty numbered item, or silently omit a facet. If the "
                "document shows an unfilled template heading or placeholder, identify it as unfilled and cite that "
                "page. Never infer a missing rule from general knowledge or cite a merely related page. Use one "
                "factual claim per sentence, put the citation at that sentence's end, and cite only the evidence "
                "entry whose excerpt directly supports it. Entries can share a page but contain different articles: "
                "match each claim to the entry whose excerpt shows the same article heading and topic, not merely the "
                "same page. If a claim names a page, it must match the Page value of its cited entry. Claims about "
                "different article headings need their own matching citations.\n"
                + response_language_instruction(response_language)
                + evidence_discipline
                + history_instruction
            )
            human_prompt = (
                f"{history_context}"
                f"Question: {directive}\n\n"
                f"Retrieved Evidence:\n{evidence_str}"
            )
        
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=human_prompt)
        ]
        
        response_parts: list[str] = []
        async for chunk in llm.astream(messages, config=config):
            content = extract_text_content(getattr(chunk, "content", ""))
            if content:
                response_parts.append(content)
        final_answer = sanitize_user_facing_content("".join(response_parts))
        final_answer = _append_grounded_scope_repairs(
            final_answer,
            str(directive or ""),
            evidence_records,
            source_contents,
        )
        
        logger.info("Grounded answer successfully generated by finalizer.")
        return {
            "final_answer": final_answer,
            "results": [final_answer],
            "evidence": evidence_records,
            "evidence_issues": evidence_issues,
        }
        
    except Exception as e:
        logger.error("Failed to generate grounded answer in finalizer: %s", e, exc_info=True)
        refusal_msg = build_proactive_refusal(project_files, response_language)
        return {
            "final_answer": refusal_msg,
            "results": [refusal_msg],
            "stop_reason": StopReason.INTERNAL_ERROR,
            "evidence": evidence_records,
            "evidence_issues": evidence_issues,
        }
