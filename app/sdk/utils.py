from typing import List, Any, Dict, Sequence
from app.sdk.types import FanoutOutcome, SearchHit

def join_result_fields(hits: List[SearchHit], field: str = "content", separator: str = "\n\n") -> str:
    """Joins a specific field of hits together into a single string."""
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
    """Flattens a list of lists into a 1D list."""
    flat_list = []
    for sublist in lst:
        if isinstance(sublist, list):
            flat_list.extend(sublist)
        else:
            flat_list.append(sublist)
    return flat_list

def unique(lst: List[Any]) -> List[Any]:
    """Deduplicates a list while preserving original ordering."""
    seen = set()
    result = []
    for item in lst:
        # If item is not hashable, we fallback to string comparison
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
    """Deduplicate search hits by id while preserving first-seen order."""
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
    """Classify per-variant fanout results into a partial-aware outcome."""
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
    """Returns a simple truncated summary of a given string."""
    if not text:
        return ""
    text_clean = " ".join(text.strip().split())
    if len(text_clean) <= max_chars:
        return text_clean
    return text_clean[:max_chars] + "..."

def infer_vendor(text: str) -> str:
    """Helper tool to infer the product vendor name from text signatures (CVE specific utility)."""
    if not text:
        return "unknown"
    import re
    # Simple regex heuristics to look for vendor signatures
    text_lower = text.lower()
    vendors = ["microsoft", "apple", "google", "linux", "cisco", "oracle", "apache", "nginx", "adobe", "ibm", "intel", "amd"]
    for v in vendors:
        if v in text_lower:
            return v
    # Look for "vendor: name" or "by name"
    match = re.search(r"(?:vendor|company|product by)\s*:\s*([\w\-]+)", text_lower)
    if match:
        return match.group(1)
    return "unknown"

def official_vendor_advisory(url: str) -> bool:
    """Determines whether a source URL is from an official vendor advisory domain (CVE specific utility)."""
    if not url:
        return False
    url_lower = url.lower()
    official_domains = [
        "microsoft.com", "apple.com", "google.com", "cisco.com", "oracle.com",
        "redhat.com", "ubuntu.com", "debian.org", "apache.org", "nginx.org",
        "adobe.com", "ibm.com", "intel.com", "amd.com", "nvd.nist.gov", "cve.org"
    ]
    return any(domain in url_lower for domain in official_domains)
