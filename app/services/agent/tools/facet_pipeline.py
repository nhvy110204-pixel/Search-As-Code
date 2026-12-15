"""Facet synthesis pipeline (T3): plan -> per-facet evidence -> compose ->
verify -> assemble, behind ``AGENT_FACET_PIPELINE_ENABLED``.

Public citation indexes always come from ``CitationEvidenceService``
(the existing invariant); the EvidenceRegistry records those public numbers
for tool/facet tracking and dedupes by (chunk_id, source_digest). A facet
with no supporting evidence gets its own "chưa nêu trong đoạn trích" segment
instead of failing the whole answer.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import re as _re
from typing import Any

from app.config.settings import settings
from app.guardrails.alignment import build_proactive_refusal
from app.sdk.utils import check_facets
from app.services.agent.evidence_registry import EvidenceRegistry
from app.services.agent.facet_tracker import FacetTracker
from app.services.agent.steps.finalizer_repairs import _bounded_evidence_hits
from app.services.rag.citation_evidence import create_citation_evidence_service
from app.services.agent.tools.contract import ToolContext
from app.services.agent.tools.mount import ToolMountFlags, compose_enabled_tools, readiness_flags
from app.services.agent.tools.registry import AgentToolRegistry, ToolCallRequest
from app.shared.enums import CitationValidationStatus
from app.shared.language import detect_response_language

logger = logging.getLogger(__name__)

MISSING_SEGMENT = "chưa nêu trong đoạn trích đã truy xuất"


def resolve_evidence_registry(state: dict[str, Any]) -> EvidenceRegistry:
    existing = state.get("evidence_registry")
    if isinstance(existing, EvidenceRegistry):
        return existing
    snapshot = state.get("evidence_registry_state")
    if isinstance(snapshot, dict):
        return EvidenceRegistry.from_state(snapshot)
    return EvidenceRegistry()


def resolve_facet_tracker(state: dict[str, Any]) -> FacetTracker:
    existing = state.get("facet_tracker")
    if isinstance(existing, FacetTracker):
        return existing
    snapshot = state.get("facet_tracker_state") or state.get("facet_tracker")
    if isinstance(snapshot, dict):
        return FacetTracker.from_state(snapshot)
    facets = state.get("facets")
    if isinstance(facets, list) and facets:
        return FacetTracker([str(f) for f in facets])
    return FacetTracker()


def select_evidence_hits(state: dict[str, Any]) -> list[Any]:
    """Same selection rule as the legacy finalizer."""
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
        hits = state.get("selected_evidence", [])
    elif state.get("history_reuse_approved") is True:
        hits = state.get("history_evidence", [])
    else:
        hits = []
    return _bounded_evidence_hits(list(hits or []))


async def _prepare_and_validate(hits: list[Any], state: dict[str, Any]):
    service = create_citation_evidence_service()
    records, issues = await asyncio.to_thread(
        functools.partial(
            service.prepare_evidence, list(hits), project_id=state.get("project_id")
        )
    )
    if records:
        statuses, contents = await asyncio.to_thread(
            functools.partial(
                service.validate_evidence_with_content,
                records,
                user_id=state.get("user_id"),
                project_id=state.get("project_id"),
            )
        )
    else:
        statuses, contents = {}, {}
    verified = [
        record for record in records
        if statuses.get(record.evidence_id) == CitationValidationStatus.SUPPORTED
        and contents.get(record.evidence_id)
    ]
    return verified, list(issues), dict(contents)


def _hit_for_record(record: Any, hits: list[Any]) -> dict[str, Any]:
    for pos, hit in enumerate(hits, 1):
        if pos == record.evidence_index and isinstance(hit, dict):
            return hit
    return {}


def _dedupe_hits(hits: list[Any]) -> list[Any]:
    """Drop hits whose chunk was already seen (first occurrence wins).

    Supplement fanout re-retrieves chunks the search loop already selected;
    feeding duplicates into ``prepare_evidence`` marks every copy as an
    ambiguous duplicate source identity and none verify.
    """
    seen: set[str] = set()
    out: list[Any] = []
    for hit in hits:
        key = _chunk_id_of_hit(hit)
        if key and key in seen:
            continue
        if key:
            seen.add(key)
        out.append(hit)
    return out


def _chunk_id_of_hit(hit: Any) -> str:
    if isinstance(hit, dict):
        meta = hit.get("metadata") if isinstance(hit.get("metadata"), dict) else {}
        return str(meta.get("chunk_id") or hit.get("chunk_id") or hit.get("id") or "")
    meta = getattr(hit, "metadata", None) or {}
    if isinstance(meta, dict) and meta.get("chunk_id"):
        return str(meta["chunk_id"])
    return str(getattr(hit, "id", "") or "")


class FacetPipeline:
    """Per-facet compose/verify orchestration over the tool registry."""

    def __init__(self, registry: AgentToolRegistry, *, cancellation: Any = None) -> None:
        self._registry = registry
        self._cancellation = cancellation

    def _context(self, state: dict[str, Any], config: Any, *, tracker: FacetTracker,
                 evidence_registry: EvidenceRegistry) -> ToolContext:
        flags = ToolMountFlags(
            has_documents=True,
            memory_enabled=bool(settings.MEMORY_RECALL_ENABLED),
            has_spill=False,
            tool_calling_enabled=bool(settings.AGENT_TOOL_CALLING_ENABLED),
            sandbox_enabled=True,
            facet_pipeline_enabled=True,
            agent_tools_enabled=True,
            **readiness_flags(),
        )
        ctx = ToolContext.from_state(
            state,
            config=config,
            cancellation=self._cancellation,
            mounted_tools=frozenset(compose_enabled_tools(flags)),
            budget_limit=settings.TOOL_CALL_BUDGET_PER_RUN,
            evidence_registry=evidence_registry,
            facet_tracker=tracker,
        )
        ctx.run_id = ctx.run_id or ctx.task_id
        ctx.turn_number = max(1, int(state.get("current_turn", 0) or 0))
        return ctx

    async def run(self, state: dict[str, Any], config: Any = None) -> dict[str, Any]:
        directive = str(state.get("directive") or "")
        language = detect_response_language(directive)
        tracker = resolve_facet_tracker(state)
        evidence_registry = resolve_evidence_registry(state)
        ctx = self._context(state, config, tracker=tracker, evidence_registry=evidence_registry)

        if not tracker.facets:
            plan = await self._registry.execute("facet.plan", ctx, {"directive": directive})
            facets = [str(f) for f in (plan.metadata.get("facets") or [])] or [directive]
            tracker = FacetTracker(facets)
            ctx.facet_tracker = tracker

        evidence_hits = _dedupe_hits(select_evidence_hits(state))
        verified, issues, contents = await _prepare_and_validate(evidence_hits, state)
        for record in verified:
            evidence_registry.register_hit(
                _hit_for_record(record, evidence_hits), evidence_index=record.evidence_index
            )

        def _supporting_records(facet_text: str) -> list[Any]:
            if len(tracker.facets) == 1:
                return list(verified)
            hit_dicts = [h for h in evidence_hits if isinstance(h, dict)]
            check = check_facets([facet_text], hit_dicts)
            row = (check.get("facets") or [{}])[0]
            wanted = {str(x) for x in (row.get("hit_ids") or [])}
            by_chunk: dict[str, Any] = {}
            for record in verified:
                hit = _hit_for_record(record, evidence_hits)
                by_chunk.setdefault(_chunk_id_of_hit(hit), record)
            exact = [by_chunk[c] for c in wanted if c in by_chunk]
            if exact:
                return exact
            # Exact-term matching is too strict for derived facet phrasings
            # (live failure: every facet got no evidence although the right
            # chunks were retrieved). Fall back to the best-overlapping
            # verified records so compose still sees the relevant excerpts;
            # citation.verify_facet remains the strict gate on the draft.
            facet_terms = set(_re.findall(r"[a-z0-9]+", facet_text.casefold()))
            scored: list[tuple[float, Any]] = []
            for record in verified:
                content = str(contents.get(record.evidence_id) or "")
                terms = set(_re.findall(r"[a-z0-9]+", content.casefold()))
                if not facet_terms or not terms:
                    continue
                scored.append((len(facet_terms & terms) / len(facet_terms), record))
            scored.sort(key=lambda item: item[0], reverse=True)
            return [record for score, record in scored[:3] if score >= 0.3]

        # Supplement missing facets once each, within the run tool budget.
        for facet in tracker.facets:
            if ctx.is_cancelled():
                ctx.throw_if_cancelled()
            if _supporting_records(facet.text):
                facet.covered = True
                continue
            if ctx.budget_limit is not None and ctx.budget_used >= ctx.budget_limit:
                continue
            fanout = await self._registry.execute(
                "retrieval.fanout", ctx,
                {"base_query": directive, "variants": [facet.text]},
            )
            new_hits = [h for h in (fanout.sources or []) if isinstance(h, dict)]
            if not new_hits:
                new_hits = [
                    h.model_dump(mode="json") for h in (fanout.metadata.get("hits") or [])
                    if hasattr(h, "model_dump")
                ]
            if new_hits:
                evidence_hits = _dedupe_hits([*evidence_hits, *new_hits])
                verified, issues, contents = await _prepare_and_validate(evidence_hits, state)
                for record in verified:
                    evidence_registry.register_hit(
                        _hit_for_record(record, evidence_hits),
                        evidence_index=record.evidence_index,
                    )
                if _supporting_records(facet.text):
                    facet.covered = True

        if not verified:
            refusal_titles = sorted({
                str(h.get("title"))
                for h in evidence_hits
                if isinstance(h, dict) and h.get("title")
            })
            refusal = build_proactive_refusal(refusal_titles, language)
            return {
                "final_answer": refusal,
                "results": [refusal],
                "evidence": [],
                "evidence_issues": issues,
                "facet_tracker_state": tracker.to_state(),
                "facets": tracker.facet_texts(),
                "evidence_registry_state": evidence_registry.to_state(),
            }

        def _entries(records: list[Any]) -> list[dict[str, Any]]:
            entries = []
            for record in records:
                hit = _hit_for_record(record, evidence_hits)
                title = str(hit.get("title") or "Document").replace("\\", "/").rsplit("/", 1)[-1]
                entries.append({
                    "evidence_index": record.evidence_index,
                    "title": title,
                    "page_number": record.page_number,
                    "content": contents.get(record.evidence_id, ""),
                })
            return entries

        single = len(tracker.facets) == 1
        per_facet_entries: list[list[dict[str, Any]]] = []
        for facet in tracker.facets:
            records = list(verified) if single else _supporting_records(facet.text)
            facet.evidence_indexes = [r.evidence_index for r in records]
            per_facet_entries.append(_entries(records))

        # Compose in parallel batches (bounded by the registry scheduler).
        compose_calls: list[ToolCallRequest] = []
        compose_slots: list[int] = []
        for idx, facet in enumerate(tracker.facets):
            if per_facet_entries[idx]:
                compose_slots.append(idx)
                compose_calls.append(ToolCallRequest("answer.compose_facet", {
                    "facet": facet.text, "directive": directive,
                    "evidence": per_facet_entries[idx], "response_language": language,
                }))
        drafts: dict[int, str] = {}
        if compose_calls:
            composed = await self._registry.execute_batch(compose_calls, ctx)
            for slot, result in zip(compose_slots, composed):
                drafts[slot] = str(result.content or "")

        async def _verify_and_maybe_retry(idx: int) -> tuple[str, str, list[str]]:
            facet = tracker.facets[idx]
            draft = drafts.get(idx, "")
            verdict_result = await self._registry.execute(
                "citation.verify_facet", ctx,
                {"facet": facet.text, "draft": draft, "evidence": per_facet_entries[idx]},
            )
            verdict = str(verdict_result.metadata.get("verdict") or "unsupported")
            reasons = [str(r) for r in (verdict_result.metadata.get("reasons") or [])]
            if verdict == "unsupported" and draft:
                retry = await self._registry.execute(
                    "answer.compose_facet", ctx,
                    {"facet": facet.text, "directive": directive,
                     "evidence": per_facet_entries[idx], "response_language": language,
                     "feedback": "; ".join(reasons)[:500]},
                )
                if retry.content:
                    draft = str(retry.content)
                    verdict_result = await self._registry.execute(
                        "citation.verify_facet", ctx,
                        {"facet": facet.text, "draft": draft, "evidence": per_facet_entries[idx]},
                    )
                    verdict = str(verdict_result.metadata.get("verdict") or "unsupported")
                    reasons = [str(r) for r in (verdict_result.metadata.get("reasons") or [])]
            return draft, verdict, reasons

        segments: list[str] = []
        validation_results: list[Any] = []
        cited_indexes: set[int] = set()
        from app.schemas.dto.source import CitationValidationResult

        for idx, facet in enumerate(tracker.facets):
            if not per_facet_entries[idx]:
                segment = f"- {facet.text}: {MISSING_SEGMENT}."
                tracker.set_draft(idx, segment, "missing_evidence", "no supporting evidence")
                segments.append(segment)
                continue
            draft, verdict, reasons = await _verify_and_maybe_retry(idx)
            if verdict == "supported" and draft.strip():
                tracker.set_draft(idx, draft, "supported", "; ".join(reasons))
                segments.append(draft.strip())
                markers = [int(m) for m in _marker.findall(draft)]
                cited_indexes.update(markers)
                validation_results.append(CitationValidationResult(
                    citation_marker=str(markers[0]) if markers else None,
                    status=CitationValidationStatus.SUPPORTED,
                    reason="Facet verified",
                ))
            else:
                segment = f"- {facet.text}: {MISSING_SEGMENT}."
                tracker.set_draft(idx, segment, "missing_evidence", "; ".join(reasons))
                segments.append(segment)

        assembled = "\n\n".join(segments)
        validated = [r for r in verified if r.evidence_index in cited_indexes]
        overall = (
            CitationValidationStatus.SUPPORTED.value
            if len(validation_results) == len(tracker.facets) and tracker.facets
            else CitationValidationStatus.PARTIALLY_SUPPORTED.value
        )
        return {
            "final_answer": assembled,
            "results": [assembled],
            "evidence": verified,
            "evidence_issues": issues,
            "validated_evidence": validated,
            "citation_validation_results": validation_results,
            "citation_overall_status": overall,
            "unverified_claims": None,
            "facet_tracker_state": tracker.to_state(),
            "facets": tracker.facet_texts(),
            "evidence_registry_state": evidence_registry.to_state(),
        }


_marker = _re.compile(r"\[(\d+)\]")

__all__ = ["FacetPipeline", "MISSING_SEGMENT", "resolve_evidence_registry", "resolve_facet_tracker", "select_evidence_hits"]
