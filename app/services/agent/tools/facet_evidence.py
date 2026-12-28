"""Evidence preparation, validation, deduplication, and grouping helpers for FacetPipeline."""
from __future__ import annotations

import asyncio
import functools
import re as _re
import sys
import unicodedata as _ud
from typing import Any

from app.services.agent.evidence_registry import EvidenceRegistry
from app.services.agent.facet_tracker import FacetTracker
from app.services.agent.steps.finalizer_repairs import _bounded_evidence_hits
from app.services.rag.citation_evidence import create_citation_evidence_service
from app.shared.enums import CitationValidationStatus

MISSING_SEGMENT = "chưa nêu trong đoạn trích đã truy xuất"

EXHAUSTIVE_MAX_CHUNKS = 0
EXHAUSTIVE_MAX_CHARS = 120_000
_EXHAUSTIVE_READ_PAGE_SIZE = 20

_COUNT_INTENT_RE = _re.compile(
    r"bao nhiêu|mấy điều|tổng số|how many|number of", _re.IGNORECASE
)
_HEADING_RE = _re.compile(
    r"(?:^|[\s#*])(Điều|Article|Chapter|Chương)\s+(\d+)\s*[.:\)]\s*\*{0,2}\s*([^\n*]{0,60})"
)
_READ_BLOCK_HEADER = _re.compile(
    r"\[chunk_id=(?P<chunk_id>[^\s\]]+) document_id=(?P<document_id>[^\s\]]+) "
    r"page=(?P<page>[^\s\]]+) chunk_index=(?P<chunk_index>[^\s\]]+) "
    r"asset_type=(?P<asset_type>[^\]]*)\]\n"
)
_MULTI_DOC_MARKERS = (
    "ca hai",
    "hai tai lieu",
    "hai van ban",
    "moi tai lieu",
    "tung tai lieu",
)


def _facade():
    return sys.modules.get("app.services.agent.tools.facet_pipeline")


def _norm_number_token(token: str) -> str:
    return token.replace(".", "").replace(",", "").replace("%", "").strip()


def _numbers_in(text: str) -> list[str]:
    return _re.findall(r"\d{1,3}(?:[.,]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?", text or "")


def _ungrounded_numbers(draft: str, evidence_contents: list[str], directive: str) -> list[str]:
    """Numbers in the draft absent from cited evidence and the directive."""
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

    clean = _re.sub(r"\[\d+\]", " ", draft or "")

    derived: set[str] = set()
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


def _build_counting_inventory(records, contents) -> list[tuple[str, int, str, int]] | None:
    """Deterministic numbered-heading inventory from verified chunks."""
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
    facade = _facade()
    factory = (
        getattr(facade, "create_citation_evidence_service", create_citation_evidence_service)
        if facade
        else create_citation_evidence_service
    )
    service = factory()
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


def _chunk_id_of_hit(hit: Any) -> str:
    if isinstance(hit, dict):
        meta = hit.get("metadata") if isinstance(hit.get("metadata"), dict) else {}
        return str(meta.get("chunk_id") or hit.get("chunk_id") or hit.get("id") or "")
    meta = getattr(hit, "metadata", None) or {}
    if isinstance(meta, dict) and meta.get("chunk_id"):
        return str(meta["chunk_id"])
    return str(getattr(hit, "id", "") or "")


def _dedupe_hits(hits: list[Any]) -> list[Any]:
    """Drop hits whose chunk was already seen (first occurrence wins)."""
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
    """Merge facets sharing one non-empty ``group_id`` into a single facet."""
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


def _parse_document_read_content(content: Any) -> dict[str, str]:
    """Extract chunk texts from ``document.read`` text blocks by header."""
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
    """Normalize one ``document.read`` source into a fanout-style hit dict."""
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


def _strip_diacritics(value: str) -> str:
    lowered = (value or "").replace("đ", "d").replace("Đ", "D").casefold()
    return "".join(
        ch for ch in _ud.normalize("NFD", lowered) if _ud.category(ch) != "Mn"
    )


def _is_multi_doc_facet(facet_text: str) -> bool:
    normalized = _strip_diacritics(facet_text)
    return any(marker in normalized for marker in _MULTI_DOC_MARKERS)
