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
from app.services.agent.tools.numeric_consistency import (
    build_expected_money,
    build_expected_split,
    check_allocation_vs_expected,
    check_money_vs_expected,
    check_band_consistency,
    check_numeric_consistency,
    extract_allocations,
    extract_bands,
    extract_total_days,
)
from app.services.agent.tools.registry import AgentToolRegistry, ToolCallRequest
from app.shared.enums import CitationValidationStatus
from app.shared.language import detect_response_language

logger = logging.getLogger(__name__)

MISSING_SEGMENT = "chưa nêu trong đoạn trích đã truy xuất"


def _norm_number_token(token: str) -> str:
    return token.replace(".", "").replace(",", "").replace("%", "").strip()


def _numbers_in(text: str) -> list[str]:
    return _re.findall(r"\d{1,3}(?:[.,]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?", text or "")


def _ungrounded_numbers(draft: str, evidence_contents: list[str], directive: str) -> list[str]:
    """Numbers in the draft absent from cited evidence and the directive.

    A number counts as grounded when it appears in the evidence or the
    directive, is the explicit result of an arithmetic step in the draft
    over grounded operands, or can be derived from grounded numbers by
    one arithmetic operation (sum, difference, product, quotient, or
    percent-of), applied to a fixpoint. Small bare counts (day
    allocations etc.) are exempt; percent and money-scale numbers are
    checked.
    """
    def _split_pools(text: str) -> tuple[set[str], set[str]]:
        plain: set[str] = set()
        pct: set[str] = set()
        for m in _re.finditer(r"(\d[\d.,]*)(%?)", text or ""):
            (pct if m.group(2) else plain).add(_norm_number_token(m.group(1)))
        return plain, pct

    grounded_plain: set[str] = set()
    grounded_pct: set[str] = set()
    for source in [*(evidence_contents or []), directive or ""]:
        p1, p2 = _split_pools(source)
        grounded_plain |= p1
        grounded_pct |= p2

    # Citation markers like [1] are not factual numbers.
    clean = _re.sub(r"\[\d+\]", " ", draft or "")

    derived: set[str] = set()
    # Explicit equations in the draft (fixpoint for chained results).
    for _ in range(3):
        added = False
        for m in _re.finditer(
            r"(\d[\d.,]*%?(?:\s*(?:x|×|\*|/|÷|\+|-)\s*\d[\d.,]*%?)+)\s*=\s*(\d[\d.,]*)",
            clean,
        ):
            operands = [
                _norm_number_token(tok)
                for tok in _re.findall(r"\d[\d.,]*%?", m.group(1))
            ]
            result = _norm_number_token(m.group(2))
            if (
                operands
                and result not in derived
                and all(
                    op in grounded_plain or op in grounded_pct or op in derived
                    for op in operands
                )
            ):
                derived.add(result)
                added = True
        if not added:
            break

    allowed_plain = grounded_plain | derived
    allowed_ints = {int(x) for x in allowed_plain if x.isdigit()}
    pct_ints = {int(x) for x in grounded_pct if x.isdigit()}

    def _derivable(c: int) -> bool:
        for a in allowed_ints:
            if c - a in allowed_ints or a - c in allowed_ints:
                return True
            if a and c % a == 0 and c // a in allowed_ints:
                return True
            if a and (c * a) in allowed_ints:
                return True
            for p in pct_ints:
                if a * p % 100 == 0:
                    inc = a * p // 100
                    if inc == c or a + inc == c or a - inc == c:
                        return True
        return False

    # Percent candidates: grounded percent, or sum of two grounded percents.
    derived_pct = {
        str(a + b)
        for a in pct_ints
        for b in pct_ints
        if str(a + b) not in grounded_pct
    }

    bad: list[str] = []
    plain_candidates: list[tuple[str, str]] = []
    for m in _re.finditer(r"(\d[\d.,]*)(%?)", clean):
        norm = _norm_number_token(m.group(1))
        if m.group(2):
            if norm not in grounded_pct and norm not in derived_pct and m.group(1) not in bad:
                bad.append(m.group(1))
        elif len(norm) > 2:
            plain_candidates.append((m.group(1), norm))

    # Fixpoint derivation over plain candidates.
    changed = True
    while changed:
        changed = False
        for raw, norm in plain_candidates:
            if norm.isdigit():
                c = int(norm)
                if c not in allowed_ints and _derivable(c):
                    allowed_ints.add(c)
                    changed = True
    for raw, norm in plain_candidates:
        if norm.isdigit():
            if int(norm) not in allowed_ints and raw not in bad:
                bad.append(raw)
        elif norm not in allowed_plain and raw not in bad:
            bad.append(raw)
    return bad

# Exhaustive-evidence canary knobs (SPEED_ACCURACY_PLAN slice D). These are
# module constants instead of settings.py entries while a parallel slice
# owns that file (merge-conflict avoidance); move them into settings if
# dynamic operation becomes necessary.
# ``EXHAUSTIVE_MAX_CHUNKS = 0`` means literally never exhaustive: replacing
# top-k retrieval with a full read of a small project is only enabled after
# a canary shows measured token/cost impact, so the safe default stays off
# until the constant is raised here with data in hand.
EXHAUSTIVE_MAX_CHUNKS = 0
EXHAUSTIVE_MAX_CHARS = 120_000
#: Page size for exhaustive ``document.read`` calls (``limit_chunks`` is
#: capped at 20 by ``DocumentReadArgs``); loading pages at this size.
_EXHAUSTIVE_READ_PAGE_SIZE = 20


_COUNT_INTENT_RE = _re.compile(
    r"bao nhiêu|mấy điều|tổng số|how many|number of", _re.IGNORECASE
)
_HEADING_RE = _re.compile(
    r"(?:^|[\s#*])(Điều|Article|Chapter|Chương)\s+(\d+)\s*[.:\)]\s*\*{0,2}\s*([^\n*]{0,60})"
)


def _build_counting_inventory(records, contents) -> list[tuple[str, int, str, int]] | None:
    """Deterministic numbered-heading inventory from verified chunks.

    Returns [(kind, number, title, evidence_index)] sorted by number when
    the headings at line starts form a complete sequence (no gaps),
    else None. Counting headings beats asking the LLM to count over
    retrieved chunks (live failure: exhaustive evidence loaded, compose
    still abstained on "how many articles").
    """
    by_num: dict[int, tuple[str, str, int]] = {}
    for record in records or []:
        content = str((contents or {}).get(record.evidence_id) or "")
        for m in _HEADING_RE.finditer(content):
            num = int(m.group(2))
            if num not in by_num:
                title = (m.group(3) or "").strip().strip("*").strip()
                by_num[num] = (m.group(1), title, record.evidence_index)
    if len(by_num) < 2:
        return None
    nums = sorted(by_num)
    if nums != list(range(nums[0], nums[-1] + 1)):
        return None
    return [(by_num[n][0], n, by_num[n][1], by_num[n][2]) for n in nums]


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


def group_facets(facet_texts: list[str], facet_groups: list[str] | None = None) -> list[str]:
    """Merge facets sharing one non-empty ``group_id`` into a single facet.

    Facets in one group allocate shares of a single total (e.g. full-pay /
    70% / unpaid days within the additional sick days); composing them
    separately lets each segment invent its own split. The merged facet
    keeps the first member's position and joins members with ``;`` so one
    compose call computes the whole split. Ungrouped facets (empty/missing
    group, or a group seen once) pass through unchanged, preserving the
    legacy behaviour when the plan model fills no groups.
    """
    groups = list(facet_groups or [])
    merged: list[str] = []
    slot_by_group: dict[str, int] = {}
    for idx, text in enumerate(facet_texts):
        key = " ".join(str(groups[idx] or "").split()).casefold() if idx < len(groups) else ""
        if key and key in slot_by_group:
            slot = slot_by_group[key]
            if text not in merged[slot]:
                merged[slot] = f"{merged[slot]}; {text}"
            continue
        if key:
            slot_by_group[key] = len(merged)
        merged.append(text)
    return merged


def _chunk_id_of_hit(hit: Any) -> str:
    if isinstance(hit, dict):
        meta = hit.get("metadata") if isinstance(hit.get("metadata"), dict) else {}
        return str(meta.get("chunk_id") or hit.get("chunk_id") or hit.get("id") or "")
    meta = getattr(hit, "metadata", None) or {}
    if isinstance(meta, dict) and meta.get("chunk_id"):
        return str(meta["chunk_id"])
    return str(getattr(hit, "id", "") or "")


_READ_BLOCK_HEADER = _re.compile(
    r"\[chunk_id=(?P<chunk_id>[^\s\]]+) document_id=(?P<document_id>[^\s\]]+) "
    r"page=(?P<page>[^\s\]]+) chunk_index=(?P<chunk_index>[^\s\]]+) "
    r"asset_type=(?P<asset_type>[^\]]*)\]\n"
)


def _parse_document_read_content(content: Any) -> dict[str, str]:
    """Extract chunk texts from ``document.read`` text blocks by header.

    Blocks are joined with a blank line, and chunk text may itself contain
    blank lines, so slicing between consecutive block headers is the only
    split that cannot corrupt contents.
    """
    text = content if isinstance(content, str) else ""
    matches = list(_READ_BLOCK_HEADER.finditer(text))
    out: dict[str, str] = {}
    for pos, match in enumerate(matches):
        end = matches[pos + 1].start() if pos + 1 < len(matches) else len(text)
        body = text[match.end():end]
        if pos + 1 < len(matches) and body.endswith("\n\n"):
            body = body[:-2]
        body = body.removesuffix("\n...[truncated by tool token budget]")
        out[match.group("chunk_id")] = body
    return out


def _build_exhaustive_hit(
    source: Any,
    content_by_chunk_id: dict[str, str],
    *,
    file_name: str,
    project_id: Any,
) -> dict[str, Any] | None:
    """Normalize one ``document.read`` source into a fanout-style hit dict.

    Accepts both rich fanout-style sources (nested ``metadata`` carrying
    digest/page_index/parser_signature) and the slim flat sources the real
    ``document.read`` handler returns; fields that are absent stay absent
    (``prepare_evidence`` then rejects that hit individually instead of the
    pipeline inventing a source identity).
    """
    if not isinstance(source, dict):
        return None
    nested = source.get("metadata") if isinstance(source.get("metadata"), dict) else {}
    metadata = {key: value for key, value in nested.items() if value is not None}
    for key in (
        "document_id", "chunk_id", "source_digest", "page_index", "page_number",
        "parser_signature", "crop", "asset_type", "image_refs", "source_schema_version",
    ):
        if source.get(key) is not None:
            metadata[key] = source[key]
    chunk_id = str(metadata.get("chunk_id") or source.get("id") or "")
    if not chunk_id:
        return None
    document_id = str(metadata.get("document_id") or "")
    metadata["chunk_id"] = chunk_id
    if document_id:
        metadata["document_id"] = document_id
    page_index = metadata.get("page_index")
    if not isinstance(page_index, int) or isinstance(page_index, bool):
        page_number = metadata.get("page_number")
        if isinstance(page_number, int) and page_number >= 1:
            metadata["page_index"] = page_number - 1
        else:
            metadata.pop("page_index", None)
    if project_id:
        metadata.setdefault("project_id", str(project_id))
    hit = dict(source)
    hit.pop("evidence_index", None)
    hit.pop("registry_index", None)
    content = source.get("content") or content_by_chunk_id.get(chunk_id) or ""
    hit.update({
        "id": chunk_id,
        "chunk_id": chunk_id,
        "document_id": document_id or None,
        "title": str(source.get("title") or file_name or "Document"),
        "content": str(content),
        "metadata": metadata,
    })
    if not isinstance(hit.get("score"), (int, float)):
        hit["score"] = 0.0
    return hit


_MULTI_DOC_MARKERS = (
    "ca hai",
    "hai tai lieu",
    "hai van ban",
    "moi tai lieu",
    "tung tai lieu",
)


def _strip_diacritics(value: str) -> str:
    import unicodedata as _ud

    lowered = (value or "").replace("đ", "d").replace("Đ", "D").casefold()
    return "".join(
        ch for ch in _ud.normalize("NFD", lowered) if _ud.category(ch) != "Mn"
    )


def _is_multi_doc_facet(facet_text: str) -> bool:
    normalized = _strip_diacritics(facet_text)
    return any(marker in normalized for marker in _MULTI_DOC_MARKERS)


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

    async def _load_exhaustive_hits(
        self,
        state: dict[str, Any],
        ctx: ToolContext,
        existing_hits: list[Any],
        *,
        reserve_calls: int,
        max_chunks: int | float | None = None,
    ) -> tuple[list[Any] | None, int]:
        """Load every chunk of the project via document.list/document.read.

        Returns ``(hits, unique_chunk_count)`` only when the whole project
        fits the effective chunk ceiling (``max_chunks`` when given, else
        ``EXHAUSTIVE_MAX_CHUNKS``) and the loaded content fits
        ``EXHAUSTIVE_MAX_CHARS``; any other outcome returns ``(None, 0)``
        so the caller keeps the pre-exhaustive hits untouched. The real
        per-document chunk count is ``chunk_count`` inside each
        ``document.list`` entry (``metadata["total"]`` counts documents,
        not chunks). ``document.read`` pages through
        ``offset_chunks``/``limit_chunks`` (handler cap 20); we advance by
        the number of chunks actually returned and stop at the count the
        inventory reported, never guessing beyond it. ``reserve_calls``
        keeps enough run budget for the compose/verify calls that follow.
        """
        project_id = state.get("project_id") or ctx.project_id
        if not project_id:
            return None, 0

        def _skip(reason: str) -> tuple[None, int]:
            logger.warning(
                "facet_pipeline exhaustive evidence skipped: %s",
                " ".join(str(reason).split())[:200],
            )
            return None, 0

        try:
            listed = await self._registry.execute("document.list", ctx, {"limit": 200})
        except Exception as exc:
            return _skip(f"document.list failed: {type(exc).__name__}: {exc}")
        if not getattr(listed, "success", False):
            return _skip("document.list failed")
        documents = (listed.metadata or {}).get("documents")
        if not isinstance(documents, list):
            return _skip("document.list metadata has no documents list")
        total_documents = (listed.metadata or {}).get("total")
        if isinstance(total_documents, int) and total_documents != len(documents):
            # Partial inventory (limit cut the list): the chunk total would
            # be understated, so exhaustive cannot be trusted.
            return _skip("document.list returned a partial inventory")

        doc_specs: list[tuple[str, str, int]] = []
        total_chunks = 0
        for document in documents:
            if not isinstance(document, dict):
                return _skip("document.list entry is not an object")
            chunk_count = document.get("chunk_count")
            document_id = document.get("document_id")
            if (
                not isinstance(chunk_count, int)
                or isinstance(chunk_count, bool)
                or chunk_count < 0
                or not document_id
            ):
                return _skip("document.list entry missing chunk_count/document_id")
            total_chunks += chunk_count
            doc_specs.append((str(document_id), str(document.get("file_name") or ""), chunk_count))
        # Effective chunk ceiling: the caller's value when given (slice G
        # passes infinity for an exhaustive command), else the module
        # canary constant. The char ceiling below is unchanged either way.
        _effective_max_chunks = (
            EXHAUSTIVE_MAX_CHUNKS if max_chunks is None else max_chunks
        )
        if total_chunks == 0 or total_chunks > _effective_max_chunks:
            return None, 0

        estimated_calls = 1 + sum(
            (count + _EXHAUSTIVE_READ_PAGE_SIZE - 1) // _EXHAUSTIVE_READ_PAGE_SIZE
            for _, _, count in doc_specs
            if count > 0
        )
        if (
            ctx.budget_limit is not None
            and ctx.budget_used + estimated_calls + reserve_calls > ctx.budget_limit
        ):
            return _skip("tool budget would be exhausted by exhaustive loading")

        existing_ids = {
            chunk_id
            for hit in existing_hits
            if (chunk_id := _chunk_id_of_hit(hit))
        }
        seen_exhaustive: set[str] = set()
        loaded: list[Any] = []
        total_chars = 0
        for document_id, file_name, chunk_count in doc_specs:
            offset = 0
            while offset < chunk_count:
                if ctx.is_cancelled():
                    return _skip("run cancelled")
                try:
                    read = await self._registry.execute(
                        "document.read", ctx,
                        {
                            "document_id": document_id,
                            "offset_chunks": offset,
                            "limit_chunks": _EXHAUSTIVE_READ_PAGE_SIZE,
                        },
                    )
                except Exception as exc:
                    return _skip(f"document.read failed: {type(exc).__name__}: {exc}")
                if not getattr(read, "success", False):
                    return _skip("document.read failed")
                metadata = read.metadata or {}
                sources: list[Any] = []
                for candidate in (read.sources, metadata.get("chunks"), metadata.get("sources")):
                    if isinstance(candidate, list) and candidate:
                        sources = candidate
                        break
                if not sources:
                    return _skip("document.read returned no chunks")
                content_by_chunk_id = _parse_document_read_content(read.content)
                page_hits: list[Any] = []
                for source in sources:
                    hit = _build_exhaustive_hit(
                        source,
                        content_by_chunk_id,
                        file_name=file_name,
                        project_id=project_id,
                    )
                    if hit is None:
                        return _skip("document.read chunk missing chunk_id")
                    chunk_id = _chunk_id_of_hit(hit)
                    page_hits.append(hit)
                    if chunk_id in seen_exhaustive:
                        continue
                    seen_exhaustive.add(chunk_id)
                    if chunk_id not in existing_ids:
                        total_chars += len(str(hit.get("content") or ""))
                        if total_chars > EXHAUSTIVE_MAX_CHARS:
                            return _skip(
                                f"char ceiling exceeded ({total_chars} > {EXHAUSTIVE_MAX_CHARS})"
                            )
                loaded.extend(page_hits)
                offset += len(sources)
        if len(seen_exhaustive) != total_chunks:
            return _skip(
                f"loaded {len(seen_exhaustive)} of {total_chunks} inventoried chunks"
            )
        return loaded, len(seen_exhaustive)

    async def run(self, state: dict[str, Any], config: Any = None) -> dict[str, Any]:
        directive = str(state.get("directive") or "")
        language = detect_response_language(directive)
        tracker = resolve_facet_tracker(state)
        evidence_registry = resolve_evidence_registry(state)
        ctx = self._context(state, config, tracker=tracker, evidence_registry=evidence_registry)
        # Slice F: only an explicit "off" skips the LLM verifier; a missing
        # key (every non-stream caller) keeps the legacy verified behaviour.
        citation_off = state.get("citation_mode") == "off"
        # Slice G: structured command template from the registry, carried
        # in state by the chat stream (never parsed from message text).
        command_instruction = str(state.get("command_instruction") or "")
        command_exhaustive = bool(state.get("command_exhaustive"))

        if not tracker.facets:
            plan = await self._registry.execute("facet.plan", ctx, {"directive": directive})
            raw_facets = [str(f) for f in (plan.metadata.get("facets") or [])] or [directive]
            raw_groups = [str(g or "") for g in (plan.metadata.get("facet_groups") or [])]
            # Facets sharing a group_id allocate one common total: compose
            # them as a single merged facet so the split is computed once.
            facets = group_facets(raw_facets, raw_groups) or [directive]
            tracker = FacetTracker(facets)
            ctx.facet_tracker = tracker

        evidence_hits = _dedupe_hits(select_evidence_hits(state))
        verified, issues, contents = await _prepare_and_validate(evidence_hits, state)
        for record in verified:
            evidence_registry.register_hit(
                _hit_for_record(record, evidence_hits), evidence_index=record.evidence_index
            )

        # Exhaustive evidence (slice D): for a project small enough to fit
        # the canary budget, read every chunk instead of trusting top-k.
        # Off by default (EXHAUSTIVE_MAX_CHUNKS == 0); any failure here --
        # tool error, missing inventory counts, char ceiling exceeded --
        # falls back to the hits above, exactly as the supplement path
        # would have run without this block.
        exhaustive_evidence_chunks = 0
        # Slice G: an exhaustive command (e.g. /find) runs exhaustive
        # loading even when the canary constant is 0, with an unbounded
        # chunk ceiling; the char ceiling inside _load_exhaustive_hits
        # still applies unchanged.
        _effective_max_chunks = (
            float("inf") if command_exhaustive else EXHAUSTIVE_MAX_CHUNKS
        )
        if (
            EXHAUSTIVE_MAX_CHUNKS > 0 or command_exhaustive
        ) and (state.get("project_id") or ctx.project_id):
            try:
                exhaustive_hits, loaded_count = await self._load_exhaustive_hits(
                    state,
                    ctx,
                    evidence_hits,
                    reserve_calls=2 * len(tracker.facets),
                    max_chunks=_effective_max_chunks,
                )
                if exhaustive_hits:
                    candidate_hits = _dedupe_hits([*evidence_hits, *exhaustive_hits])
                    candidate_verified, candidate_issues, candidate_contents = (
                        await _prepare_and_validate(candidate_hits, state)
                    )
                    evidence_hits = candidate_hits
                    verified, issues, contents = (
                        candidate_verified, candidate_issues, candidate_contents,
                    )
                    for record in verified:
                        evidence_registry.register_hit(
                            _hit_for_record(record, evidence_hits),
                            evidence_index=record.evidence_index,
                        )
                    exhaustive_evidence_chunks = loaded_count
                    logger.info(
                        "facet_pipeline exhaustive evidence loaded chunks=%s evidence_hits=%s",
                        loaded_count, len(evidence_hits),
                    )
            except Exception as exc:
                logger.warning(
                    "facet_pipeline exhaustive evidence skipped: %s: %s",
                    type(exc).__name__, " ".join(str(exc).split())[:200],
                )
                exhaustive_evidence_chunks = 0

        def _diversify_records(records: list[Any], facet_text: str) -> list[Any]:
            """Ensure multi-document facets see evidence from >1 document.

            Live failure: a facet asking for both documents' definitions
            received only attendance chunks and answered that the leave
            definition was "not provided". When the facet text explicitly
            spans both documents, append the best-overlapping verified
            record from another document (max 4 records total).
            """
            if not records or len(records) >= 4 or len(tracker.facets) == 1:
                return records
            if not _is_multi_doc_facet(facet_text):
                return records
            doc_ids = {str(r.document_id) for r in records}
            if len(doc_ids) >= 2:
                return records
            from app.sdk.utils import _facet_tokens

            facet_terms = set(_facet_tokens(facet_text))
            best: Any = None
            best_score = -1.0
            for record in verified:
                if str(record.document_id) in doc_ids:
                    continue
                terms = set(_facet_tokens(str(contents.get(record.evidence_id) or "")))
                score = len(facet_terms & terms) / len(facet_terms) if facet_terms else 0.0
                if score > best_score:
                    best, best_score = record, score
            return [*records, best] if best is not None else records

        def _coverage_weak(facet_text: str, records: list[Any]) -> bool:
            """True when assigned records exist but do not adequately cover
            the facet: a multi-document facet served from a single document
            (when other documents are available), or the best record's term
            overlap with the facet is weak. Weak coverage triggers one
            supplement fanout even though records are non-empty — the live
            misses were facets answered from the wrong document's chunks
            while the right chunks existed in `verified` but unassigned.
            """
            if not records:
                return True
            if _is_multi_doc_facet(facet_text):
                doc_ids = {str(r.document_id) for r in records}
                if len(doc_ids) < 2:
                    all_doc_ids = {str(r.document_id) for r in verified}
                    if len(all_doc_ids) >= 2:
                        return True
            from app.sdk.utils import _facet_tokens

            facet_terms = set(_facet_tokens(facet_text))
            if not facet_terms:
                return False
            best = 0.0
            for record in records:
                terms = set(_facet_tokens(str(contents.get(record.evidence_id) or "")))
                if terms:
                    best = max(best, len(facet_terms & terms) / len(facet_terms))
            return best < 0.5

        def _supporting_records(
            facet_text: str, provenance_indexes: set[int] | None = None
        ) -> list[Any]:
            if len(tracker.facets) == 1:
                records = list(verified)
            else:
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
                    records = exact
                else:
                    # Exact-term matching is too strict for derived facet
                    # phrasings (live failure: every facet got no evidence
                    # although the right chunks were retrieved). Fall back
                    # to the best-overlapping verified records so compose
                    # still sees the relevant excerpts; citation.verify_facet
                    # remains the strict gate on the draft.
                    from app.sdk.utils import _facet_tokens

                    facet_terms = set(_facet_tokens(facet_text))
                    scored: list[tuple[float, Any]] = []
                    for record in verified:
                        content = str(contents.get(record.evidence_id) or "")
                        terms = set(_facet_tokens(content))
                        if not facet_terms or not terms:
                            continue
                        scored.append((len(facet_terms & terms) / len(facet_terms), record))
                    scored.sort(key=lambda item: item[0], reverse=True)
                    records = [
                        record for score, record in scored[:5] if score >= 0.2
                    ]
            # Provenance assignment: chunks this facet's own supplement
            # fanout retrieved belong to the facet even when lexical
            # matching cannot see it (facet language != chunk language).
            if provenance_indexes:
                by_index = {r.evidence_index: r for r in verified}
                seen = {r.evidence_index for r in records}
                for ix in sorted(provenance_indexes):
                    rec = by_index.get(ix)
                    if rec is not None and ix not in seen:
                        records.append(rec)
                        seen.add(ix)
            return _diversify_records(records, facet_text)

        # Supplement missing or weakly covered facets once each, within the
        # run tool budget. Hits a facet's own fanout returns are recorded
        # as that facet's provenance evidence so compose assignment does
        # not depend solely on lexical facet/chunk matching.
        provenance_by_facet: dict[int, set[int]] = {}
        for facet_idx, facet in enumerate(tracker.facets):
            if ctx.is_cancelled():
                ctx.throw_if_cancelled()
            records = _supporting_records(facet.text, provenance_by_facet.get(facet_idx))
            if records and not _coverage_weak(facet.text, records):
                facet.covered = True
                continue
            if ctx.budget_limit is not None and ctx.budget_used >= ctx.budget_limit:
                continue
            fanout = await self._registry.execute(
                "retrieval.fanout", ctx,
                {"base_query": directive, "variants": list(dict.fromkeys([facet.text, directive]))},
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
                new_chunk_ids = {_chunk_id_of_hit(h) for h in new_hits}
                prov = {
                    r.evidence_index for r in verified
                    if _chunk_id_of_hit(_hit_for_record(r, evidence_hits)) in new_chunk_ids
                }
                if prov:
                    provenance_by_facet[facet_idx] = prov
                if _supporting_records(facet.text, provenance_by_facet.get(facet_idx)):
                    facet.covered = True

        if not verified:
            refusal_titles = sorted({
                str(h.get("title"))
                for h in evidence_hits
                if isinstance(h, dict) and h.get("title")
            })
            refusal = build_proactive_refusal(refusal_titles, language)
            refusal_result: dict[str, Any] = {
                "final_answer": refusal,
                "results": [refusal],
                "evidence": [],
                "evidence_issues": issues,
                "facet_tracker_state": tracker.to_state(),
                "facets": tracker.facet_texts(),
                "evidence_registry_state": evidence_registry.to_state(),
            }
            if exhaustive_evidence_chunks:
                refusal_result["exhaustive_evidence_chunks"] = exhaustive_evidence_chunks
            return refusal_result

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

        # Deterministic inventory for counting/listing intents: build it
        # from heading lines in the verified chunks (exhaustive loads give
        # full coverage; top-k hits usually still contain the headings).
        counting_inventory = None
        if command_exhaustive or _COUNT_INTENT_RE.search(directive):
            counting_inventory = _build_counting_inventory(verified, contents)

        single = len(tracker.facets) == 1
        per_facet_entries: list[list[dict[str, Any]]] = []
        for facet_idx, facet in enumerate(tracker.facets):
            records = (
                list(verified)
                if single
                else _supporting_records(facet.text, provenance_by_facet.get(facet_idx))
            )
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
                    "instruction": command_instruction,
                }))
        drafts: dict[int, str] = {}
        if compose_calls:
            composed = await self._registry.execute_batch(compose_calls, ctx)
            for slot, result in zip(compose_slots, composed):
                drafts[slot] = str(result.content or "")

        numeric_warnings: list[dict[str, Any]] = []
        # (kind, facet_index) pairs that already used their one numeric
        # recompose, so the assembled-text check below never repairs the
        # same facet a second time.
        numeric_repair_attempted: set[tuple[str, int]] = set()

        async def _verify_and_maybe_retry(idx: int) -> tuple[str, str, list[str]]:
            facet = tracker.facets[idx]
            draft = drafts.get(idx, "")

            async def _verify(draft_text: str) -> tuple[str, list[str]]:
                # Slice F off mode: never call the LLM verifier (initial or
                # repair rounds). A non-empty draft counts as supported so
                # the deterministic checkers below still run (and repair
                # exactly once on a violation); empty stays unsupported.
                if citation_off:
                    return ("supported" if draft_text.strip() else "unsupported"), []
                result = await self._registry.execute(
                    "citation.verify_facet", ctx,
                    {"facet": facet.text, "draft": draft_text, "evidence": per_facet_entries[idx]},
                )
                return (
                    str(result.metadata.get("verdict") or "unsupported"),
                    [str(r) for r in (result.metadata.get("reasons") or [])],
                )

            verdict, reasons = await _verify(draft)
            if verdict == "unsupported" and draft:
                retry = await self._registry.execute(
                    "answer.compose_facet", ctx,
                    {"facet": facet.text, "directive": directive,
                     "evidence": per_facet_entries[idx], "response_language": language,
                     "instruction": command_instruction,
                     "feedback": "; ".join(reasons)[:500]},
                )
                if retry.content:
                    draft = str(retry.content)
                    verdict, reasons = await _verify(draft)
            # Deterministic numeric check (no LLM): a supported draft whose
            # pay-category day counts miss the total stated in the question
            # gets ONE recompose with the concrete violation as feedback,
            # mirroring the unsupported-retry budget above. A draft that
            # still violates is kept verbatim with an internal warning --
            # numbers are never silently rewritten by code.
            if verdict == "supported" and draft:
                total = extract_total_days(facet.text) or extract_total_days(directive)
                violations = check_numeric_consistency(draft, total=total)
                if violations:
                    numeric_repair_attempted.add(("total", idx))
                    retry = await self._registry.execute(
                        "answer.compose_facet", ctx,
                        {"facet": facet.text, "directive": directive,
                         "evidence": per_facet_entries[idx], "response_language": language,
                         "instruction": command_instruction,
                         "feedback": violations[0].message[:500]},
                    )
                    if retry.content:
                        draft = str(retry.content)
                        verdict, reasons = await _verify(draft)
                    violations = check_numeric_consistency(draft, total=total)
                    if violations:
                        warning = {
                            "facet_index": idx,
                            "total": violations[0].total,
                            "parts": violations[0].parts,
                            "parts_sum": violations[0].parts_sum,
                            "message": violations[0].message,
                        }
                        numeric_warnings.append(warning)
                        logger.warning(
                            "facet_pipeline numeric inconsistency kept verbatim facet=%s total=%s parts=%s sum=%s",
                            idx, violations[0].total, violations[0].parts, violations[0].parts_sum,
                        )
                        reasons = [*reasons, f"numeric_warning: {violations[0].message}"]
            # Premise-based split check (no LLM): catches drafts that assign
            # every additional day to full pay although prior usage plus the
            # evidence caps imply a remainder at 70% (live miss: only one
            # category carried a number, so the total check stayed silent).
            if verdict == "supported" and draft:
                expected = build_expected_split(
                    directive, facet.text,
                    [str(e.get("content") or "") for e in per_facet_entries[idx]],
                )
                premise_violations = (
                    check_allocation_vs_expected(draft, expected) if expected else []
                )
                if premise_violations and ("premise", idx) not in numeric_repair_attempted:
                    numeric_repair_attempted.add(("premise", idx))
                    retry = await self._registry.execute(
                        "answer.compose_facet", ctx,
                        {"facet": facet.text, "directive": directive,
                         "evidence": per_facet_entries[idx], "response_language": language,
                         "instruction": command_instruction,
                         "feedback": premise_violations[0].message[:500]},
                    )
                    if retry.content:
                        draft = str(retry.content)
                        verdict, reasons = await _verify(draft)
                    if verdict == "supported" and expected is not None:
                        premise_violations = check_allocation_vs_expected(draft, expected)
                    if premise_violations:
                        violation = premise_violations[0]
                        numeric_warnings.append({
                            "facet_index": idx,
                            "kind": "allocation_expected",
                            "scope": "facet",
                            "expected": violation.expected_parts,
                            "parts": violation.draft_parts,
                            "prior_used": violation.prior_used,
                            "additional_days": violation.additional_days,
                            "message": violation.message,
                        })
                        logger.warning(
                            "facet_pipeline allocation-vs-premises kept verbatim facet=%s expected=%s draft=%s",
                            idx, violation.expected_parts, violation.draft_parts,
                        )
                        reasons = [*reasons, f"numeric_warning: {violation.message}"]
            # Money-premise check (no LLM): grade salary + seniority uplift
            # + KPI percentage recomputed from explicit premises (live miss:
            # draft used the pre-uplift grade base as if it already
            # included the uplift, then applied the KPI % to that base).
            if verdict == "supported" and draft:
                expected_money = build_expected_money(
                    directive,
                    [str(e.get("content") or "") for e in per_facet_entries[idx]],
                )
                money_violations = (
                    check_money_vs_expected(draft, expected_money) if expected_money else []
                )
                if money_violations and ("money", idx) not in numeric_repair_attempted:
                    numeric_repair_attempted.add(("money", idx))
                    retry = await self._registry.execute(
                        "answer.compose_facet", ctx,
                        {"facet": facet.text, "directive": directive,
                         "evidence": per_facet_entries[idx], "response_language": language,
                         "instruction": command_instruction,
                         "feedback": money_violations[0].message[:500]},
                    )
                    if retry.content:
                        draft = str(retry.content)
                        verdict, reasons = await _verify(draft)
                    if verdict == "supported" and expected_money is not None:
                        money_violations = check_money_vs_expected(draft, expected_money)
                    if money_violations:
                        violation = money_violations[0]
                        numeric_warnings.append({
                            "facet_index": idx,
                            "kind": "money_expected",
                            "scope": "facet",
                            "expected": {
                                "base": violation.expected_base,
                                "bonus": violation.expected_bonus,
                                "total": violation.expected_total,
                            },
                            "parts": violation.draft_claims,
                            "message": violation.message,
                        })
                        reasons = [*reasons, f"numeric_warning: {violation.message}"]
            # Numeric grounding (no LLM): numbers stated in the draft must
            # appear in the cited evidence or the directive, or be results
            # of arithmetic steps over grounded operands. One recompose
            # with the offending numbers as feedback; still-ungrounded
            # numbers are kept verbatim with a warning (never rewritten).
            if verdict == "supported" and draft:
                _grounding = _ungrounded_numbers(
                    draft,
                    [str(e.get("content") or "") for e in per_facet_entries[idx]],
                    directive,
                )
                if _grounding and ("grounding", idx) not in numeric_repair_attempted:
                    numeric_repair_attempted.add(("grounding", idx))
                    retry = await self._registry.execute(
                        "answer.compose_facet", ctx,
                        {"facet": facet.text, "directive": directive,
                         "evidence": per_facet_entries[idx], "response_language": language,
                         "instruction": command_instruction,
                         "feedback": (f"Các số sau không có trong đoạn trích được trích dẫn: {', '.join(_grounding[:6])}. Chỉ dùng số có trong đoạn trích hoặc trong câu hỏi, hoặc suy ra bằng phép tính ghi rõ các số hạng.")[:500]},
                    )
                    if retry.content:
                        draft = str(retry.content)
                        verdict, reasons = await _verify(draft)
                    if verdict == "supported":
                        _grounding = _ungrounded_numbers(
                            draft,
                            [str(e.get("content") or "") for e in per_facet_entries[idx]],
                            directive,
                        )
                    if _grounding:
                        logger.warning(
                            "facet_pipeline ungrounded numbers kept verbatim facet=%s numbers=%s",
                            idx, _grounding[:6],
                        )
                        reasons = [*reasons, f"numeric_warning: ungrounded numbers {', '.join(_grounding[:6])}"]
            return draft, verdict, reasons

        segments: list[str] = []
        validation_results: list[Any] = []
        cited_indexes: set[int] = set()
        from app.schemas.dto.source import CitationValidationResult

        inventory_injected = False
        for idx, facet in enumerate(tracker.facets):
            if (
                counting_inventory
                and not inventory_injected
                and _COUNT_INTENT_RE.search(f"{facet.text} {directive}")
            ):
                inventory_injected = True
                kind0 = counting_inventory[0][0]
                nums = [n for _, n, _, _ in counting_inventory]
                if language == "en":
                    header = (
                        f"There are {len(counting_inventory)} {kind0.lower()}s in total "
                        f"(from {nums[0]} to {nums[-1]}):"
                    )
                else:
                    header = f"Tổng cộng {len(counting_inventory)} {kind0.lower()} (từ {kind0} {nums[0]} đến {kind0} {nums[-1]}):"
                lines = [header]
                for kind, num, title, evid_idx in counting_inventory:
                    title_part = f" {title}" if title else ""
                    lines.append(f"- {kind} {num}.{title_part} [{evid_idx}]")
                segment = "\n".join(lines)
                tracker.set_draft(idx, segment, "supported", "deterministic heading inventory")
                segments.append(segment)
                cited_indexes.update(ev for _, _, _, ev in counting_inventory)
                validation_results.append(CitationValidationResult(
                    citation_marker=str(counting_inventory[0][3]),
                    status=CitationValidationStatus.SUPPORTED,
                    reason="Deterministic heading inventory",
                ))
                continue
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

        # Assembled-text numeric checks: per-facet drafts can each pass
        # while the joined answer contradicts itself (ungrouped facets
        # each state one allocation category, so the per-draft check
        # stays silent by design), and a seniority band applied in one
        # segment may contradict a derived value stated in another.
        # Run both checks over the joined text; on a violation,
        # recompose the single facet carrying the offending clause once
        # with the violation message as feedback. Still-violating text
        # is kept verbatim with a warning -- numbers are never silently
        # rewritten by code.
        assembled_total = extract_total_days(directive)
        if assembled_total is None:
            for facet in tracker.facets:
                assembled_total = extract_total_days(facet.text)
                if assembled_total is not None:
                    break

        expected_money_assembled = build_expected_money(
            directive, [str(v) for v in contents.values()]
        )
        expected_assembled = build_expected_split(
            directive,
            next(
                (f.text for f in tracker.facets if extract_total_days(f.text) is not None),
                directive,
            ),
            [str(v) for v in contents.values()],
        )

        def _assembled_violations(text: str) -> list[tuple[str, Any]]:
            found: list[tuple[str, Any]] = [
                ("band", band_violation) for band_violation in check_band_consistency(text)
            ]
            if assembled_total is not None:
                found.extend(
                    ("total", total_violation)
                    for total_violation in check_numeric_consistency(text, total=assembled_total)
                )
            if expected_assembled is not None:
                found.extend(
                    ("premise", premise_violation)
                    for premise_violation in check_allocation_vs_expected(text, expected_assembled)
                )
            if expected_money_assembled is not None:
                found.extend(
                    ("money", money_violation)
                    for money_violation in check_money_vs_expected(text, expected_money_assembled)
                )
            return found

        def _violating_facet_index(kind: str, violation: Any) -> int | None:
            if kind == "band":
                # The segment carrying the band clause (and its assigned
                # days), even when the derived value sits in another one.
                for seg_idx, segment in enumerate(segments):
                    if tracker.facets[seg_idx].verdict != "supported":
                        continue
                    if any(
                        clause.band_low == violation.band_low
                        and clause.band_high == violation.band_high
                        and clause.assigned_days == violation.assigned_days
                        for clause in extract_bands(segment)
                    ):
                        return seg_idx
                return None
            # Allocation totals span segments: repair the last segment
            # contributing a pay-category count, where the contradiction
            # is completed.
            candidates = [
                seg_idx
                for seg_idx, segment in enumerate(segments)
                if tracker.facets[seg_idx].verdict == "supported" and extract_allocations(segment)
            ]
            return candidates[-1] if candidates else None

        def _warning_for(kind: str, seg_idx: int | None, violation: Any) -> dict[str, Any]:
            if kind == "band":
                return {
                    "facet_index": seg_idx,
                    "kind": "seniority_band",
                    "scope": "assembled",
                    "band_low": violation.band_low,
                    "band_high": violation.band_high,
                    "derived_years": violation.derived_years,
                    "assigned_days": violation.assigned_days,
                    "message": violation.message,
                }
            if kind == "money":
                return {
                    "facet_index": seg_idx,
                    "kind": "money_expected",
                    "scope": "assembled",
                    "expected": {
                        "base": violation.expected_base,
                        "bonus": violation.expected_bonus,
                        "total": violation.expected_total,
                    },
                    "parts": violation.draft_claims,
                    "message": violation.message,
                }
            if kind == "premise":
                return {
                    "facet_index": seg_idx,
                    "kind": "allocation_expected",
                    "scope": "assembled",
                    "expected": violation.expected_parts,
                    "parts": violation.draft_parts,
                    "prior_used": violation.prior_used,
                    "additional_days": violation.additional_days,
                    "message": violation.message,
                }
            return {
                "facet_index": seg_idx,
                "kind": "allocation_total",
                "scope": "assembled",
                "total": violation.total,
                "parts": violation.parts,
                "parts_sum": violation.parts_sum,
                "message": violation.message,
            }

        assembled_violations = _assembled_violations("\n\n".join(segments))
        if assembled_violations:
            kind, violation = assembled_violations[0]
            target_idx = _violating_facet_index(kind, violation)
            segment_replaced = False
            if (
                target_idx is not None
                and (kind, target_idx) not in numeric_repair_attempted
                and per_facet_entries[target_idx]
            ):
                numeric_repair_attempted.add((kind, target_idx))
                retry = await self._registry.execute(
                    "answer.compose_facet", ctx,
                    {"facet": tracker.facets[target_idx].text, "directive": directive,
                     "evidence": per_facet_entries[target_idx], "response_language": language,
                     "instruction": command_instruction,
                     "feedback": violation.message[:500]},
                )
                if retry.content:
                    new_draft = str(retry.content)
                    if citation_off:
                        # Slice F off mode: no LLM verify on assembled-text
                        # repairs either; a non-empty recompose replaces.
                        retry_supported = bool(new_draft.strip())
                        retry_reasons: list[str] = []
                    else:
                        retry_verdict = await self._registry.execute(
                            "citation.verify_facet", ctx,
                            {"facet": tracker.facets[target_idx].text, "draft": new_draft,
                             "evidence": per_facet_entries[target_idx]},
                        )
                        retry_supported = (
                            str(retry_verdict.metadata.get("verdict") or "unsupported")
                            == "supported"
                        )
                        retry_reasons = [
                            str(r) for r in (retry_verdict.metadata.get("reasons") or [])
                        ]
                    if retry_supported:
                        segments[target_idx] = new_draft.strip()
                        tracker.set_draft(
                            target_idx, new_draft, "supported", "; ".join(retry_reasons),
                        )
                        segment_replaced = True
            if segment_replaced:
                cited_indexes = set()
                validation_results = []
                for seg_idx, facet in enumerate(tracker.facets):
                    if facet.verdict != "supported":
                        continue
                    markers = [int(m) for m in _marker.findall(segments[seg_idx])]
                    cited_indexes.update(markers)
                    validation_results.append(CitationValidationResult(
                        citation_marker=str(markers[0]) if markers else None,
                        status=CitationValidationStatus.SUPPORTED,
                        reason="Facet verified",
                    ))
            for kind2, violation2 in _assembled_violations("\n\n".join(segments)):
                seg_idx2 = _violating_facet_index(kind2, violation2)
                if any(warning.get("message") == violation2.message for warning in numeric_warnings):
                    continue
                numeric_warnings.append(_warning_for(kind2, seg_idx2, violation2))
                logger.warning(
                    "facet_pipeline assembled numeric inconsistency kept verbatim kind=%s facet=%s message=%s",
                    kind2, seg_idx2, violation2.message,
                )

        assembled = "\n\n".join(segments)
        validated = [r for r in verified if r.evidence_index in cited_indexes]
        overall = (
            CitationValidationStatus.SUPPORTED.value
            if len(validation_results) == len(tracker.facets) and tracker.facets
            else CitationValidationStatus.PARTIALLY_SUPPORTED.value
        )
        # The loop's citation builder matches validated records against
        # state ``selected_evidence`` hits; the native tool-calling path no
        # longer routes through the sandbox executor/validator that used
        # to populate it, so the pipeline must publish its own hits here
        # or every marker looks orphaned and the answer is suppressed.
        selected_hits: list[dict[str, Any]] = []
        for hit in evidence_hits:
            if isinstance(hit, dict):
                selected_hits.append(dict(hit))
            elif hasattr(hit, "model_dump"):
                selected_hits.append(hit.model_dump(mode="json"))
        result: dict[str, Any] = {
            "final_answer": assembled,
            "results": [assembled],
            "evidence": verified,
            "evidence_issues": issues,
            "validated_evidence": validated,
            "selected_evidence": selected_hits,
            "selected_evidence_run_id": str(state.get("task_id") or state.get("run_id") or ""),
            "selected_evidence_turn": int(state.get("current_turn", 0) or 0),
            "evidence_reuse_approved": True,
            "citation_validation_results": validation_results,
            "citation_overall_status": overall,
            "unverified_claims": None,
            "numeric_consistency_warnings": numeric_warnings or None,
            "facet_tracker_state": tracker.to_state(),
            "facets": tracker.facet_texts(),
            "evidence_registry_state": evidence_registry.to_state(),
        }
        if exhaustive_evidence_chunks:
            result["exhaustive_evidence_chunks"] = exhaustive_evidence_chunks
        return result


_marker = _re.compile(r"\[(\d+)\]")

__all__ = ["EXHAUSTIVE_MAX_CHARS", "EXHAUSTIVE_MAX_CHUNKS", "FacetPipeline", "MISSING_SEGMENT", "group_facets", "resolve_evidence_registry", "resolve_facet_tracker", "select_evidence_hits"]
