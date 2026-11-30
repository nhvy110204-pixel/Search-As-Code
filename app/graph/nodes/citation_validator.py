import logging
import re
from typing import Any

from app.graph.state.agent_state import AgentState
from app.schemas.dto.source import CitationValidationResult, EvidenceRecord
from app.services.rag.citation_evidence import create_citation_evidence_service
from app.shared.enums import CitationValidationStatus, StopReason

logger = logging.getLogger(__name__)

_CITATION_PATTERN = re.compile(r"\[(\d+|cit-[0-9a-f]{24})\]")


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


async def citation_validator_node(state: AgentState) -> dict:
    final_answer = state.get("final_answer", "") or ""
    stop_reason = state.get("stop_reason")
    refusal_reasons = {
        StopReason.INSUFFICIENT_EVIDENCE,
        StopReason.STAGNATED,
        StopReason.REPEATED_TOOL_FAILURES,
        StopReason.CITATION_VALIDATION_FAILED,
        StopReason.MAX_TURNS_REACHED,
    }
    if stop_reason in refusal_reasons:
        return {
            "validated_evidence": [],
            "citation_validation_results": [],
            "unverified_claims": None,
        }

    markers = _CITATION_PATTERN.findall(final_answer)
    if not markers:
        logger.info("Final answer contains no citation markers")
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

    validated = create_citation_evidence_service().validate_evidence(
        list(requested.values()),
        user_id=state.get("user_id"),
        project_id=state.get("project_id"),
    )
    results: list[CitationValidationResult] = []
    valid_evidence_ids: set[str] = set()
    invalid_markers: list[str] = []
    for marker, evidence, pre_status in marker_targets:
        status = pre_status
        evidence_id = evidence.evidence_id if evidence else None
        if status is None:
            status = validated.get(
                evidence_id or "",
                CitationValidationStatus.INVALID_REFERENCE,
            )
        if status == CitationValidationStatus.SUPPORTED and evidence is not None:
            valid_evidence_ids.add(evidence.evidence_id)
        else:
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
    updates: dict[str, Any] = {
        "citation_validation_results": results,
        "citation_overall_status": overall.value,
        "validated_evidence": [
            item for item in requested.values() if item.evidence_id in valid_evidence_ids
        ],
        "unverified_claims": invalid_markers or None,
    }
    if invalid_markers:
        retry_count += 1
        updates["citation_retry_counter"] = retry_count
        if retry_count >= 2:
            updates["stop_reason"] = StopReason.CITATION_VALIDATION_FAILED
        logger.warning(
            "Citation references failed evidence validation",
            extra={"invalid_marker_count": len(invalid_markers), "retry_count": retry_count},
        )
    else:
        logger.info("All final-answer citation references have validated source evidence")
    return updates
