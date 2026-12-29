import re
import unicodedata
from typing import List, Any, Dict, Sequence
from app.sdk.types import FanoutOutcome, SearchHit

def join_result_fields(hits: List[SearchHit], field: str = "content", separator: str = "\n\n") -> str:
    values = []
    for hit in hits:
        if isinstance(hit, dict):
            val = hit.get(field, "")
        elif hasattr(hit, field):
            val = getattr(hit, field)
        else:
            val = ""
        if val:
            values.append(str(val))
    return separator.join(values)

def flatten(lst: List[List[Any]]) -> List[Any]:
    flat_list = []
    for sublist in lst:
        if isinstance(sublist, list):
            flat_list.extend(sublist)
        else:
            flat_list.append(sublist)
    return flat_list

def unique(lst: List[Any]) -> List[Any]:
    seen = set()
    result = []
    for item in lst:
        try:
            h = item
            is_new = h not in seen
            if is_new:
                seen.add(h)
        except TypeError:
            h = str(item)
            is_new = h not in seen
            if is_new:
                seen.add(h)
        if is_new:
            result.append(item)
    return result

def dedupe_hits_by_id(hits: List[Any]) -> List[Any]:
    seen = set()
    result = []
    for hit in hits:
        hit_id = hit.get("id") if isinstance(hit, dict) else getattr(hit, "id", None)
        if hit_id in seen:
            continue
        seen.add(hit_id)
        result.append(hit)
    return result


def build_fanout_outcome(
    variants: Sequence[str],
    results: Sequence[Any],
) -> FanoutOutcome:
    variant_status: Dict[str, str] = {}
    successful: list[list[Any]] = []
    for variant, result in zip(variants, results):
        if isinstance(result, TimeoutError):
            variant_status[variant] = "timeout"
        elif isinstance(result, BaseException):
            variant_status[variant] = "failed"
        else:
            variant_status[variant] = "completed"
            successful.append(result if isinstance(result, list) else [])
    flat = [hit for group in successful for hit in group]
    return FanoutOutcome(
        hits=dedupe_hits_by_id(flat),
        variant_status=variant_status,
        degraded=any(status != "completed" for status in variant_status.values()),
        total_before_dedup=len(flat),
    )


def summarize(text: str, max_chars: int = 500) -> str:
    if not text:
        return ""
    text_clean = " ".join(text.strip().split())
    if len(text_clean) <= max_chars:
        return text_clean
    return text_clean[:max_chars] + "..."

def infer_vendor(text: str) -> str:
    if not text:
        return "unknown"
    import re

    text_lower = text.lower()
    vendors = ["microsoft", "apple", "google", "linux", "cisco", "oracle", "apache", "nginx", "adobe", "ibm", "intel", "amd"]
    for v in vendors:
        if v in text_lower:
            return v

    match = re.search(r"(?:vendor|company|product by)\s*:\s*([\w\-]+)", text_lower)
    if match:
        return match.group(1)
    return "unknown"

def official_vendor_advisory(url: str) -> bool:
    if not url:
        return False
    url_lower = url.lower()
    official_domains = [
        "microsoft.com", "apple.com", "google.com", "cisco.com", "oracle.com",
        "redhat.com", "ubuntu.com", "debian.org", "apache.org", "nginx.org",
        "adobe.com", "ibm.com", "intel.com", "amd.com", "nvd.nist.gov", "cve.org"
    ]
    return any(domain in url_lower for domain in official_domains)


_FACET_STOPWORDS = frozenset({

    "va", "cua", "la", "co", "duoc", "trong", "cho", "voi", "nhu", "the",
    "nao", "nay", "do", "se", "khong", "mot", "cac", "nhung", "hoac", "khi",
    "neu", "thi", "den", "tu", "ve", "tren", "duoi", "khi", "nao",
    "and", "the", "of", "to", "in", "for", "on", "with", "is", "are", "a", "an",
})


def _facet_tokens(text: str) -> list[str]:
    lowered = (text or "").replace("đ", "d").replace("Đ", "D").casefold()
    decomposed = unicodedata.normalize("NFD", lowered)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    tokens = re.findall(r"[a-z0-9]+", stripped)
    return [
        token for token in tokens
        if token not in _FACET_STOPWORDS and (len(token) >= 2 or token.isdigit())
    ]


def _hit_source_id(hit: Any) -> str:
    if isinstance(hit, dict):
        metadata = hit.get("metadata") if isinstance(hit.get("metadata"), dict) else {}
        return str(metadata.get("chunk_id") or hit.get("id") or "")
    metadata = getattr(hit, "metadata", None) or {}
    if isinstance(metadata, dict) and metadata.get("chunk_id"):
        return str(metadata["chunk_id"])
    return str(getattr(hit, "id", "") or "")


def check_facets(facets: List[str], hits: List[Any]) -> Dict[str, Any]:
    hit_token_sets: list[tuple[str, set[str]]] = []
    for hit in hits or []:
        content = hit.get("content") if isinstance(hit, dict) else getattr(hit, "content", "")
        hit_token_sets.append((_hit_source_id(hit), set(_facet_tokens(str(content or "")))))

    facet_results: list[Dict[str, Any]] = []
    covered_facets: list[str] = []
    missing_facets: list[str] = []
    for facet in facets or []:
        facet_text = str(facet)
        terms = _facet_tokens(facet_text)
        required = set(terms)
        supporting = [
            source_id
            for source_id, tokens in hit_token_sets
            if required and required <= tokens
        ]
        covered = bool(supporting)
        if covered:
            covered_facets.append(facet_text)
        else:
            missing_facets.append(facet_text)
        best_missing = sorted(required) if required else []
        if not covered and hit_token_sets and required:
            best_overlap = max(
                (len(required & tokens) for _, tokens in hit_token_sets),
                default=0,
            )
            for _, tokens in hit_token_sets:
                if len(required & tokens) == best_overlap:
                    best_missing = sorted(required - tokens)
                    break
        facet_results.append({
            "facet": facet_text,
            "covered": covered,
            "hit_ids": supporting[:3],
            "missing_terms": [] if covered else best_missing,
        })

    total = len(facet_results)
    return {
        "coverage": (len(covered_facets) / total) if total else 1.0,
        "covered": covered_facets,
        "missing": missing_facets,
        "facets": facet_results,
    }
