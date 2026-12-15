import asyncio
import logging
import json
import re
import unicodedata
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from app.observability.metrics import record_citation_filtered
from app.services.agent.steps.agent_state import AgentState
from app.schemas.dto.source import CitationValidationResult, EvidenceRecord
from app.services.rag.citation_evidence import create_citation_evidence_service
from app.shared.enums import CitationValidationStatus, StopReason

logger = logging.getLogger(__name__)


from app.services.agent.steps.citation_support import (  # noqa: E402,F401
    _CITATION_PATTERN,
    _RETRIEVAL_SCOPE_PATTERN,
    _SUBPART_LABEL_PATTERN,
    _article_section_supports_scoped_gap,
    _as_evidence,
    _citation_article_mismatch,
    _citation_concept_mismatch,
    _citation_occurrences,
    _citation_page_locator_supported,
    _citation_page_mismatch,
    _claims_by_marker,
    _empty_numbered_answer_items,
    _incomplete_requested_subparts,
    _is_uncited_claim,
    _missing_answer_facets,
    _missing_requested_subparts,
    _normalized_evidence_text,
    _overall_status,
    _parse_json_response,
    _remove_sentences_with_invalid_citations,
    _remove_unverified_sentences,
    _semantically_unsupported_markers,
    _strong_lexical_support,
    _subpart_blocks,
    _uncited_factual_sentences,
    numbers_in_text,
)

# Explicit-absence refusal used when validation fails twice with no usable
# evidence: say plainly that the project documents may not cover the asked
# topic instead of a generic unverified-claims sentence (Phase 4 review P2).
_UNVERIFIED_REFUSAL = (
    "Không tìm thấy thông tin phù hợp trong tài liệu của dự án để trả lời "
    "đã kiểm chứng cho câu hỏi này. Tài liệu có thể không đề cập đến chủ "
    "đề được hỏi; hãy thử hỏi về nội dung có trong tài liệu."
)


def _validate_compute_answer(
    state: AgentState, final_answer: str, missing_subparts: list[str]
) -> dict:
    """Verify a compute-completed answer against the executed stdout.

    Passes only when every number in the answer appears in the sandbox
    output (and no requested sub-question is missing); invented numbers
    go through the normal retry-then-refuse path.
    """
    stdout_numbers = numbers_in_text(str(state.get("compute_stdout") or ""))
    invented = sorted(numbers_in_text(final_answer) - stdout_numbers)
    problems: list[str] = []
    if invented:
        problems.append(
            "Computed answer contains numbers not present in execution "
            f"output: {invented}"
        )
    problems.extend(
        f"Missing answer for requested sub-question ({label})"
        for label in missing_subparts
    )
    if not problems:
        return {
            "validated_evidence": [],
            "citation_validation_results": [
                CitationValidationResult(
                    status=CitationValidationStatus.SUPPORTED,
                    reason="Verified against sandbox execution output",
                )
            ],
            "citation_overall_status": CitationValidationStatus.SUPPORTED.value,
            "unverified_claims": None,
        }
    retry_count = int(state.get("citation_retry_counter", 0) or 0) + 1
    updates: dict[str, Any] = {
        "validated_evidence": [],
        "citation_validation_results": [
            CitationValidationResult(
                status=CitationValidationStatus.UNSUPPORTED,
                reason="Computed answer does not match execution output",
            )
        ],
        "citation_overall_status": CitationValidationStatus.UNSUPPORTED.value,
        "citation_retry_counter": retry_count,
    }
    if retry_count >= 2:
        updates["final_answer"] = _UNVERIFIED_REFUSAL
        updates["unverified_claims"] = None
        updates["stop_reason"] = StopReason.CITATION_VALIDATION_FAILED
    else:
        updates["unverified_claims"] = problems
    return updates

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
    # Compute completion bypass: a marker-free answer to a verified
    # compute turn is checked against executed stdout instead of evidence
    # citations. Marker-bearing answers always take the normal path.
    if (
        state.get("compute_completed")
        and state.get("compute_turn") == state.get("current_turn")
        and not markers
    ):
        return _validate_compute_answer(state, final_answer, missing_subparts)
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
                updates["final_answer"] = _UNVERIFIED_REFUSAL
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
        logger.warning(
            "Citation validation rejected items: %s",
            [str(item)[:300] for item in unverified_items[:12]],
            extra={"retry_count": retry_count},
        )
        retry_count += 1
        updates["citation_retry_counter"] = retry_count
        if retry_count >= 2:
            # Excerpts per marker let the filter rescue the individual
            # table cells a rejected row's evidence actually supports.
            marker_sources: dict[str, str] = {}
            for marker_name, marker_evidence, _pre in marker_targets:
                if marker_evidence is None:
                    continue
                content = source_contents.get(marker_evidence.evidence_id)
                if isinstance(content, str) and content:
                    marker_sources[marker_name] = content
            filtered_answer = _remove_unverified_sentences(
                final_answer,
                set(invalid_markers),
                unsupported_occurrences,
                marker_sources,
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
                    from app.services.agent.steps.finalizer_repairs import _append_grounded_scope_repairs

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
                record_citation_filtered("filtered_partial")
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
                record_citation_filtered("refusal")
                updates["stop_reason"] = StopReason.CITATION_VALIDATION_FAILED
                updates["final_answer"] = _UNVERIFIED_REFUSAL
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
