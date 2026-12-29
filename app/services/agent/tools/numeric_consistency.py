from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass


def _normalize(text: str) -> str:
    lowered = (text or "").replace("đ", "d").replace("Đ", "D").casefold()
    decomposed = unicodedata.normalize("NFD", lowered)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


@dataclass(frozen=True)
class NumericViolation:
    total: int
    parts: dict[str, int]
    parts_sum: int
    message: str


@dataclass(frozen=True)
class BandClause:
    band_low: int
    band_high: int
    assigned_days: int | None
    start: int
    end: int


@dataclass(frozen=True)
class BandViolation:
    band_low: int
    band_high: int
    derived_years: int
    assigned_days: int
    message: str


_TOTAL_PATTERNS: tuple[re.Pattern[str], ...] = (

    re.compile(r"\bthem\s+(\d+)\s*ngay\b"),

    re.compile(r"\btiep\s+(\d+)\s*ngay\b"),
    re.compile(r"\b(\d+)\s*ngay\s+nghi\s+om\s+(?:moi|nay|lan\s+nay)\b"),
    re.compile(r"\b(\d+)\s*ngay\b[^.;:]{0,25}?\bthem\b"),

    re.compile(r"\badditional\s+(\d+)\s*days?\b"),
    re.compile(r"\b(\d+)\s*days?\b[^.;:]{0,25}?\badditional\b"),

    re.compile(r"\btong\s+(?:cong\s+)?(\d+)\s*ngay\b"),
    re.compile(r"\bin total\s+(\d+)\s*days?\b"),
    re.compile(r"\btotal of\s+(\d+)\s*days?\b"),
)


def extract_total_days(text: str | None) -> int | None:
    if not text:
        return None
    normalized = _normalize(text)
    for pattern in _TOTAL_PATTERNS:
        match = pattern.search(normalized)
        if match:
            return int(match.group(1))
    return None


_NUMBER_RE = re.compile(r"(\d+)\s*(?:ngay|days?)\b")
_FORWARD_CATEGORIES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("full_pay", re.compile(r"(?:huong\s+)?nguyen\s+luong\b|full(?:y)?\s*(?:paid|salary)\b")),
    ("pct70", re.compile(r"70\s*%")),
    ("unpaid", re.compile(r"khong\s+(?:duoc\s+)?luong\b|unpaid\b")),
)
_REVERSE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("full_pay", re.compile(r"\b(?:nguyen\s+luong|full\s*(?:pay|salary))\s*[:\-]\s*(\d+)\s*(?:ngay|days?)\b")),
    ("pct70", re.compile(r"\b70\s*%\s*[:\-]\s*(\d+)\s*(?:ngay|days?)\b")),
    ("unpaid", re.compile(r"\b(?:khong\s+luong|unpaid)\s*[:\-]\s*(\d+)\s*(?:ngay|days?)\b")),
)
_CLAUSE_END_RE = re.compile(r"[.;:\n,]")
_LOOKAHEAD_CHARS = 60


def _is_cap_restatement(normalized: str, number_start: int, category_end: int) -> bool:
    before = normalized[max(0, number_start - 40):number_start]
    if re.search(r"\btoi\s+da\b", before):
        return True
    after = normalized[category_end:category_end + 16]
    return after.lstrip().startswith("trong nam")


def extract_allocations(text: str | None) -> dict[str, int]:
    if not text:
        return {}
    normalized = _normalize(text)
    candidates: list[tuple[int, str, int]] = []
    for match in _NUMBER_RE.finditer(normalized):
        window = normalized[match.end():match.end() + _LOOKAHEAD_CHARS]
        clause_end = _CLAUSE_END_RE.search(window)
        if clause_end:
            window = window[:clause_end.start()]
        best: tuple[int, str, int] | None = None
        for category, pattern in _FORWARD_CATEGORIES:
            cat_match = pattern.search(window)
            if cat_match and (best is None or cat_match.start() < best[0]):
                best = (cat_match.start(), category, match.end() + cat_match.end())
        if best is None:
            continue
        if _is_cap_restatement(normalized, match.start(), best[2]):
            continue
        candidates.append((match.start(), best[1], int(match.group(1))))
    for category, pattern in _REVERSE_PATTERNS:
        for match in pattern.finditer(normalized):
            if _is_cap_restatement(normalized, match.start(1), match.end()):
                continue
            candidates.append((match.start(1), category, int(match.group(1))))
    parts: dict[str, int] = {}
    for _pos, category, days in sorted(candidates):
        parts[category] = days
    return parts


_BAND_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\btu\s+(?:du\s+)?(\d+)\s+nam\s+den\s+(?:duoi\s+)?(\d+)\s+nam\b"),
    re.compile(r"\btu\s+(?:du\s+)?(\d+)\s+den\s+(?:duoi\s+)?(\d+)\s+nam\b"),
    re.compile(r"\btu\s+(?:du\s+)?(\d+)\s*(?:-|\u2013|\u2014)\s*(?:duoi\s*)?(\d+)\s+nam\b"),
)
_SENTENCE_END_RE = re.compile(r"[.!?\n]")
_SENIORITY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\btham\s*nien\b[^.!?\n;]{0,80}?\b(\d+)\s*nam\b"),
    re.compile(r"\b(\d+)\s*nam\s+tham\s*nien\b"),
)


_ORDINAL_BAND_RE = re.compile(
    r"(?:\btu\s+)?nam\s+thu\s+(\d+|muoi\s+mot|[a-z]+)\s+den\s+truoc\s+nam\s+thu\s+(\d+|muoi\s+mot|[a-z]+)\b"
)
_ORDINAL_WORDS = {
    "nhat": 1,
    "nhi": 2,
    "hai": 2,
    "ba": 3,
    "tu": 4,
    "bon": 4,
    "nam": 5,
    "sau": 6,
    "bay": 7,
    "tam": 8,
    "chin": 9,
    "muoi": 10,
    "muoi mot": 11,
}


def _ordinal_value(token: str) -> int | None:
    token = " ".join(token.strip().split())
    if token.isdigit():
        return int(token)
    return _ORDINAL_WORDS.get(token)
_YEAR_PAIR_RE = re.compile(r"\bnam\s+(\d{4})\b[^.!?\n]{0,80}?\bnam\s+(\d{4})\b")


def _sentence_span(normalized: str, pos: int) -> tuple[int, int]:
    start = 0
    for boundary in ".!?\n":
        start = max(start, normalized.rfind(boundary, 0, pos) + 1)
    end_match = _SENTENCE_END_RE.search(normalized, pos)
    end = end_match.start() if end_match else len(normalized)
    return start, end


def _mask_spans(text: str, spans: list[tuple[int, int]]) -> str:
    if not spans:
        return text
    chars = list(text)
    for start, end in spans:
        for i in range(start, min(end, len(chars))):
            if chars[i] != "\n":
                chars[i] = " "
    return "".join(chars)


def _find_bands(normalized: str) -> list[BandClause]:
    raw: list[tuple[int, int, int, int]] = []
    for pattern in _BAND_PATTERNS:
        for match in pattern.finditer(normalized):
            raw.append((match.start(), match.end(), int(match.group(1)), int(match.group(2))))
    for match in _ORDINAL_BAND_RE.finditer(normalized):
        low = _ordinal_value(match.group(1))
        high = _ordinal_value(match.group(2))
        if low is not None and high is not None and low < high:
            raw.append((match.start(), match.end(), low, high))
    raw.sort(key=lambda item: (item[0], -(item[1] - item[0])))
    spans: list[tuple[int, int, int, int]] = []
    occupied_until = -1
    for start, end, low, high in raw:
        if start < occupied_until:
            continue
        spans.append((start, end, low, high))
        occupied_until = end
    bands: list[BandClause] = []
    for idx, (start, end, low, high) in enumerate(spans):
        sent_start, sent_end = _sentence_span(normalized, start)
        assigned: int | None = None
        next_start = spans[idx + 1][0] if idx + 1 < len(spans) and spans[idx + 1][0] < sent_end else sent_end
        forward = _NUMBER_RE.search(normalized, end, next_start)
        if forward:
            assigned = int(forward.group(1))
        else:
            prev_end = sent_start
            if idx > 0 and spans[idx - 1][0] >= sent_start:
                prev_end = spans[idx - 1][1]
            backward = list(_NUMBER_RE.finditer(normalized, prev_end, start))
            if backward:
                assigned = int(backward[-1].group(1))
        bands.append(BandClause(band_low=low, band_high=high, assigned_days=assigned, start=start, end=end))
    return bands


def extract_bands(text: str | None) -> list[BandClause]:
    if not text:
        return []
    return _find_bands(_normalize(text))


def _derived_years_normalized(normalized: str, bands: list[BandClause]) -> tuple[int, int] | None:
    masked = _mask_spans(normalized, [(band.start, band.end) for band in bands])
    candidates: list[tuple[int, int]] = []
    for pattern in _SENIORITY_PATTERNS:
        for match in pattern.finditer(masked):
            candidates.append((match.start(), int(match.group(1))))
    if candidates:
        candidates.sort()
        pos, years = candidates[0]
        return years, pos
    for match in _YEAR_PAIR_RE.finditer(masked):
        diff = int(match.group(2)) - int(match.group(1))
        if diff > 0:
            return diff, match.start()
    return None


def extract_derived_years(text: str | None) -> int | None:
    if not text:
        return None
    normalized = _normalize(text)
    found = _derived_years_normalized(normalized, _find_bands(normalized))
    return found[0] if found else None


def check_band_consistency(text: str | None) -> list[BandViolation]:
    if not text:
        return []
    normalized = _normalize(text)
    bands = _find_bands(normalized)
    if not bands:
        return []
    found = _derived_years_normalized(normalized, bands)
    if found is None:
        return []
    derived_years, derived_pos = found
    containing_exists = any(band.band_low <= derived_years < band.band_high for band in bands)
    violations: list[BandViolation] = []
    seen: set[tuple[int, int, int, int]] = set()
    for band in bands:
        if band.assigned_days is None or band.band_low >= band.band_high:
            continue
        if band.band_low <= derived_years < band.band_high:
            continue
        sent_start, sent_end = _sentence_span(normalized, band.start)
        same_sentence = sent_start <= derived_pos < sent_end
        if containing_exists and not same_sentence:
            continue
        key = (band.band_low, band.band_high, derived_years, band.assigned_days)
        if key in seen:
            continue
        seen.add(key)
        message = (
            f"Seniority band mismatch: derived seniority is {derived_years} years, "
            f"outside the stated band [{band.band_low}, {band.band_high}) years, "
            f"but the draft assigns {band.assigned_days} days to that band. "
            f"Apply the band that contains {derived_years} years and use its assigned value."
        )
        violations.append(BandViolation(
            band_low=band.band_low,
            band_high=band.band_high,
            derived_years=derived_years,
            assigned_days=band.assigned_days,
            message=message,
        ))
    return violations


def check_numeric_consistency(
    text: str | None,
    *,
    total: int | None = None,
    directive: str | None = None,
    include_bands: bool = False,
) -> list[NumericViolation | BandViolation]:
    violations: list[NumericViolation | BandViolation] = []
    resolved_total = total if total is not None else extract_total_days(directive)
    if resolved_total is not None:
        parts = extract_allocations(text)
        if len(parts) >= 2:
            parts_sum = sum(parts.values())
            if parts_sum != resolved_total:
                detail = ", ".join(f"{name}={parts[name]}" for name in sorted(parts))
                message = (
                    f"Numeric split inconsistent with the total of {resolved_total} days: "
                    f"{detail} sums to {parts_sum}, not {resolved_total}. "
                    f"Recompute the split so the day counts sum to {resolved_total} days, "
                    f"keeping each count under its correct pay label."
                )
                violations.append(NumericViolation(
                    total=resolved_total, parts=dict(parts), parts_sum=parts_sum, message=message,
                ))
    if include_bands:
        violations.extend(check_band_consistency(text))
    return violations


_PRIOR_USED_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bda\s+(?:nghi\s+om\s+|dung\s+nghi\s+om\s+|dung\s+|nghi\s+)?(\d+)\s*ngay\b"),
    re.compile(r"\bsu\s+dung\s+(\d+)\s*ngay\b"),
    re.compile(r"\b(\d+)\s*ngay\b[^.;]{0,30}?\bda\s+(?:nghi|dung)\b"),
)
_FULL_CAP_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"huong\s+nguyen\s+luong\s+toi\s+da\s+(\d+)\s*ngay"),
    re.compile(r"nguyen\s+luong\s+toi\s+da\s+(\d+)\s*ngay"),
    re.compile(r"toi\s+da\s+(\d+)\s*ngay[^.;]{0,40}?nguyen\s+luong"),
)
_SECOND_CAP_RE = re.compile(
    r"vuot\s+qua\s+(\d+)\s*ngay[^.;]{0,60}?khong\s+qua\s+(\d+)\s*ngay"
)
_SECOND_CAP_FALLBACK_RE = re.compile(r"khong\s+qua\s+(\d+)\s*ngay[^.;]{0,40}?70\s*%")
_ZERO_CATEGORY_RE = re.compile(r"khong\s+co\s+ngay\s+nao\b([^.;\n]{0,48})")


@dataclass(frozen=True)
class ExpectedSplit:
    prior_used: int
    additional_days: int
    full_cap: int
    second_cap: int | None
    parts: dict[str, int]


@dataclass(frozen=True)
class AllocationExpectedViolation:
    expected_parts: dict[str, int]
    draft_parts: dict[str, int]
    prior_used: int
    additional_days: int
    message: str


def extract_prior_used_days(text: str | None) -> int | None:
    if not text:
        return None
    normalized = _normalize(text)
    for pattern in _PRIOR_USED_PATTERNS:
        match = pattern.search(normalized)
        if match:
            return int(match.group(1))
    return None


def extract_pay_caps(texts: list[str]) -> tuple[int | None, int | None]:
    joined = _normalize("\n".join(texts or []))
    full_cap: int | None = None
    for pattern in _FULL_CAP_PATTERNS:
        match = pattern.search(joined)
        if match:
            full_cap = int(match.group(1))
            break
    second_cap: int | None = None
    for match in _SECOND_CAP_RE.finditer(joined):
        if full_cap is not None and int(match.group(1)) == full_cap:
            second_cap = int(match.group(2))
            break
        if second_cap is None:
            second_cap = int(match.group(2))
    if second_cap is None:
        match = _SECOND_CAP_FALLBACK_RE.search(joined)
        if match:
            second_cap = int(match.group(1))
    return full_cap, second_cap


def expected_sick_leave_split(
    prior_used: int,
    additional_days: int,
    full_cap: int,
    second_cap: int | None = None,
) -> dict[str, int]:
    full = min(additional_days, max(0, full_cap - prior_used))
    rest = additional_days - full
    if second_cap is not None:
        pct70 = min(rest, max(0, second_cap - (prior_used + full)))
        unpaid = rest - pct70
    else:
        pct70, unpaid = rest, 0
    return {"full_pay": full, "pct70": pct70, "unpaid": unpaid}


def build_expected_split(
    directive: str | None,
    facet_text: str | None,
    evidence_texts: list[str],
) -> ExpectedSplit | None:
    prior = extract_prior_used_days(directive)
    additional = extract_total_days(facet_text) or extract_total_days(directive)
    full_cap, second_cap = extract_pay_caps(evidence_texts)
    if prior is None or additional is None or full_cap is None:
        return None
    return ExpectedSplit(
        prior_used=prior,
        additional_days=additional,
        full_cap=full_cap,
        second_cap=second_cap,
        parts=expected_sick_leave_split(prior, additional, full_cap, second_cap),
    )


def _explicit_zero_categories(normalized: str) -> dict[str, int]:
    zeros: dict[str, int] = {}

    for match in re.finditer(r"khong\s+co\s+ngay\s+nao\b", normalized):
        window = normalized[match.end():match.end() + 48].split(";")[0].split("\n")[0]
        if "70" in window:
            zeros.setdefault("pct70", 0)
        elif "nguyen luong" in window:
            zeros.setdefault("full_pay", 0)
        elif "luong" in window:
            zeros.setdefault("unpaid", 0)
    return zeros


def check_allocation_vs_expected(
    text: str | None,
    expected: ExpectedSplit,
) -> list[AllocationExpectedViolation]:
    if not text:
        return []
    parts = extract_allocations(text)
    for category, days in _explicit_zero_categories(_normalize(text)).items():
        parts.setdefault(category, days)
    present = {k: parts[k] for k in expected.parts if k in parts}
    if not present:
        return []
    mismatched = {k: v for k, v in present.items() if expected.parts.get(k) != v}
    if not mismatched:
        return []
    exp = expected.parts
    message = (
        f"Allocation inconsistent with premises: already used {expected.prior_used} "
        f"full-pay sick days, annual full-pay cap is {expected.full_cap} days"
        + (f" and the 70% tier ends at {expected.second_cap} days" if expected.second_cap else "")
        + f", for {expected.additional_days} additional sick days the expected split is "
        f"full_pay={exp.get('full_pay')}, pct70={exp.get('pct70')}, unpaid={exp.get('unpaid')}; "
        f"the draft states {present}. Recompute the split from "
        f"{expected.prior_used} already used + {expected.additional_days} additional against the caps, "
        f"keeping each count under its correct pay label."
    )
    return [AllocationExpectedViolation(
        expected_parts=dict(exp),
        draft_parts=dict(present),
        prior_used=expected.prior_used,
        additional_days=expected.additional_days,
        message=message,
    )]


_GRADE_RE = re.compile(r"\bngach\s+([abc])\b")
_KPI_GRADE_RE = re.compile(r"\bloai\s+([a-d])\b")
_SENIORITY_UPLIFT_RE = re.compile(
    r"tham\s+nien\s+tu\s+du\s+(\d+)\s*nam\s+tro\s+len[^.;]{0,100}?(\d+)\s*%"
)
_MONEY_RE = re.compile(r"(\d{1,3}(?:\.\d{3})+)")


@dataclass(frozen=True)
class ExpectedMoney:
    grade_base: int
    seniority_years: int
    seniority_threshold: int
    seniority_pct: int
    base_amount: int
    bonus_pct: int | None = None
    bonus_amount: int | None = None
    total_amount: int | None = None


@dataclass(frozen=True)
class MoneyExpectedViolation:
    expected_base: int
    expected_bonus: int | None
    expected_total: int | None
    draft_claims: dict[str, int]
    message: str


def _money_value(text: str) -> int | None:
    digits = text.replace(".", "")
    return int(digits) if digits.isdigit() else None


def build_expected_money(
    directive: str | None,
    evidence_texts: list[str],
) -> ExpectedMoney | None:
    if not directive:
        return None
    normalized_directive = _normalize(directive)
    grade_match = _GRADE_RE.search(normalized_directive)
    years = extract_derived_years(directive)
    if not grade_match or years is None:
        return None
    grade = grade_match.group(1)
    joined = _normalize("\n".join(evidence_texts or []))
    grade_base: int | None = None
    grade_re = re.compile(rf"ngach\s+{grade}\b[^.;]{{0,60}}?(\d{{1,3}}(?:\.\d{{3}})+)")
    match = grade_re.search(joined)
    if match:
        grade_base = _money_value(match.group(1))
    uplift = _SENIORITY_UPLIFT_RE.search(joined)
    if grade_base is None or uplift is None:
        return None
    threshold, pct = int(uplift.group(1)), int(uplift.group(2))
    base_amount = grade_base
    if years >= threshold:
        base_amount = grade_base + grade_base * pct // 100
    bonus_pct: int | None = None
    bonus_amount: int | None = None
    total_amount: int | None = None
    kpi_match = _KPI_GRADE_RE.search(normalized_directive)
    if kpi_match:
        letter = kpi_match.group(1)
        bonus_re = re.compile(rf"loai\s+{letter}\s*:\s*thuong\s+(\d+)\s*%")
        bonus_match = bonus_re.search(joined)
        if bonus_match:
            bonus_pct = int(bonus_match.group(1))
            bonus_amount = base_amount * bonus_pct // 100
            total_amount = base_amount + bonus_amount
    return ExpectedMoney(
        grade_base=grade_base,
        seniority_years=years,
        seniority_threshold=threshold,
        seniority_pct=pct,
        base_amount=base_amount,
        bonus_pct=bonus_pct,
        bonus_amount=bonus_amount,
        total_amount=total_amount,
    )


def _claimed_money(normalized: str, labels: tuple[str, ...]) -> int | None:
    for match in re.finditer("|".join(re.escape(label) for label in labels), normalized):
        window = normalized[match.end():match.end() + 90]
        money = _MONEY_RE.search(window)
        if money:
            return _money_value(money.group(1))
    return None


def check_money_vs_expected(
    text: str | None,
    expected: ExpectedMoney,
) -> list[MoneyExpectedViolation]:
    if not text:
        return []
    normalized = _normalize(text)
    claims: dict[str, int] = {}
    base_claim = _claimed_money(normalized, ("luong co ban",))
    if base_claim is not None:
        claims["base"] = base_claim
    bonus_claim = _claimed_money(normalized, ("tien thuong kpi", "thuong kpi"))
    if bonus_claim is not None:
        claims["bonus"] = bonus_claim
    total_claim = _claimed_money(normalized, ("tong thu nhap",))
    if total_claim is not None:
        claims["total"] = total_claim
    expected_map = {
        "base": expected.base_amount,
        "bonus": expected.bonus_amount,
        "total": expected.total_amount,
    }
    mismatched = {
        key: (value, expected_map[key])
        for key, value in claims.items()
        if expected_map.get(key) is not None and expected_map[key] != value
    }
    if not mismatched:
        return []
    message = (
        f"Money amounts inconsistent with premises: grade base salary is "
        f"{expected.grade_base}, seniority {expected.seniority_years} years "
        f"(>= {expected.seniority_threshold} years earns +{expected.seniority_pct}%) "
        f"so base amount is {expected.base_amount}"
        + (
            f"; KPI bonus at {expected.bonus_pct}% is {expected.bonus_amount} "
            f"and total is {expected.total_amount}"
            if expected.bonus_amount is not None
            else ""
        )
        + f"; draft states {claims}. Recompute from the grade salary with the "
        f"seniority uplift applied first, then the KPI percentage on that base."
    )
    return [MoneyExpectedViolation(
        expected_base=expected.base_amount,
        expected_bonus=expected.bonus_amount,
        expected_total=expected.total_amount,
        draft_claims=dict(claims),
        message=message,
    )]


__all__ = [
    "AllocationExpectedViolation",
    "ExpectedMoney",
    "MoneyExpectedViolation",
    "BandClause",
    "BandViolation",
    "ExpectedSplit",
    "NumericViolation",
    "build_expected_money",
    "build_expected_split",
    "check_allocation_vs_expected",
    "check_money_vs_expected",
    "check_band_consistency",
    "check_numeric_consistency",
    "expected_sick_leave_split",
    "extract_allocations",
    "extract_bands",
    "extract_derived_years",
    "extract_pay_caps",
    "extract_prior_used_days",
    "extract_total_days",
]
