"""Deterministic numeric-consistency check for allocation answers.

Catches one narrow, observed failure class: an answer splits ONE total
(e.g. the additional sick days in the question) across pay categories
(full pay / 70% / unpaid), but the per-category day counts do not sum to
that total. This is pure code, no LLM: it only fires when

* a total is stated in the directive/facet input (``extract_total_days``),
* at least two pay categories carry an explicit day count in the draft, and
* the counts (last mention per category) do not sum to the total.

Deliberately NOT checked: single-category statements (a remainder like
"7 full-pay days remain"), cap restatements ("at most 20 full-pay days
per year" -- excluded by the ``toi da``/``trong nam`` guards), word
numbers ("bảy ngày"), and any allocation whose total is not stated.
When in doubt it stays silent rather than flagging a correct answer.

Band check (``check_band_consistency``): catches the observed q1 failure
class -- a draft states a seniority of 7 years but applies the
"from 3 to under 5 years" band and its 16 days. It only fires when all
three elements are explicit in the text being checked: a band clause
("tu du X nam den duoi Y nam" / "tu X nam den Y nam" and the shared-unit
/ hyphen variants), a derived seniority value ("N nam" attached to
"tham nien", or the difference of two explicit "nam YYYY" year marks in
one sentence), and an assigned day count ("N ngay") in the same sentence
as the band. A violation is a derived value outside [low, high).
Deliberately NOT checked: word numbers ("bay nam"), a band that is
never stated, a derived value that is never stated, an assigned value
in a different sentence from the band, "N nam kinh nghiem/cong tac"
wording without "tham nien" or a year pair, and table enumerations --
when another stated band contains the derived value and the derived
mention is not in the flagged band's sentence, the other bands are
treated as table rows, not as the applied band.

Premise split check (``check_allocation_vs_expected``): recomputes the
expected split deterministically from explicit premises only -- prior-used
days in the directive, the additional-days total, and the pay caps stated
in the evidence -- and flags drafts whose stated categories (numeric or
explicit "no days" claims) differ. Catches the observed miss where the
draft assigned all additional days to full pay although prior usage plus
the cap imply a remainder at 70%. Unstated premises -> no check.
"""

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
    """One explicit seniority band clause found in normalized text."""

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


# --- total extraction from the question / facet input ---------------------

_TOTAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    # "ốm thêm 9 ngày" / "9 ngày ốm thêm" / "them 9 ngay nghi"
    re.compile(r"\bthem\s+(\d+)\s*ngay\b"),
    # "nghỉ ốm tiếp 8 ngày" / "8 ngày nghỉ ốm mới"
    re.compile(r"\btiep\s+(\d+)\s*ngay\b"),
    re.compile(r"\b(\d+)\s*ngay\s+nghi\s+om\s+(?:moi|nay|lan\s+nay)\b"),
    re.compile(r"\b(\d+)\s*ngay\b[^.;:]{0,25}?\bthem\b"),
    # "additional 9 days"
    re.compile(r"\badditional\s+(\d+)\s*days?\b"),
    re.compile(r"\b(\d+)\s*days?\b[^.;:]{0,25}?\badditional\b"),
    # "tổng 9 ngày" / "tổng cộng 9 ngày" (but not "tổng tối đa 20 ngày":
    # the intervening words keep that cap from matching here)
    re.compile(r"\btong\s+(?:cong\s+)?(\d+)\s*ngay\b"),
    re.compile(r"\bin total\s+(\d+)\s*days?\b"),
    re.compile(r"\btotal of\s+(\d+)\s*days?\b"),
)


def extract_total_days(text: str | None) -> int | None:
    """Total day count an allocation must sum to, or None if unstated."""
    if not text:
        return None
    normalized = _normalize(text)
    for pattern in _TOTAL_PATTERNS:
        match = pattern.search(normalized)
        if match:
            return int(match.group(1))
    return None


# --- per-category day counts in a draft -----------------------------------
#
# Each explicit "N ngay/N days" number is classified by the NEAREST pay
# category phrase that follows it within the same clause (the lookahead
# stops at clause/sentence punctuation). Scanning number-by-number --
# instead of one regex per category -- keeps a comma-separated allocation
# list ("7 ngay ..., 2 ngay ..., 0 ngay ...") from being swallowed into a
# single cross-category match. A colon-list form ("nguyen luong: 7 ngay")
# is handled by a reverse pass. Later mentions overwrite earlier ones.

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
    """True for annual-cap statements that are inputs, not allocations."""
    before = normalized[max(0, number_start - 40):number_start]
    if re.search(r"\btoi\s+da\b", before):
        return True
    after = normalized[category_end:category_end + 16]
    return after.lstrip().startswith("trong nam")


def extract_allocations(text: str | None) -> dict[str, int]:
    """Last explicit day count per pay category in ``text``.

    Drafts commonly restate the inputs first (cap, already used, remainder)
    and list the allocation last, so the last mention per category is the
    allocation value; cap restatements are excluded outright.
    """
    if not text:
        return {}
    normalized = _normalize(text)
    candidates: list[tuple[int, str, int]] = []  # (number position, category, days)
    for match in _NUMBER_RE.finditer(normalized):
        window = normalized[match.end():match.end() + _LOOKAHEAD_CHARS]
        clause_end = _CLAUSE_END_RE.search(window)
        if clause_end:
            window = window[:clause_end.start()]
        best: tuple[int, str, int] | None = None  # (category offset, category, category end)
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


# --- seniority-band check --------------------------------------------------
#
# A band clause is one of the explicit Vietnamese forms below (on
# normalized text): "tu du 3 nam den duoi 5 nam", "tu 3 nam den 5 nam",
# the shared-unit form "tu du 3 den duoi 5 nam", and the hyphen form
# "tu 3 - 5 nam". The assigned value is the first explicit "N ngay"
# after the band within the same sentence (bounded by the next band),
# falling back to the last "N ngay" before the band in that sentence.
# The derived seniority is an explicit "N nam" tied to "tham nien", or
# the difference of two explicit "nam YYYY" marks within one sentence;
# band spans are masked out first so a band's own bounds can never be
# mistaken for the derived value.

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
# Ordinal-word bands ("tu nam thu nhat den truoc nam thu ba"): models often
# paraphrase the document's digit bands ("tu du 1 nam den duoi 3 nam") in
# ordinal words. Only the "den truoc" (before) form is recognised, mapped
# to the half-open interval [low, high) like the digit forms.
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
    """Explicit seniority band clauses in ``text`` (normalized offsets)."""
    if not text:
        return []
    return _find_bands(_normalize(text))


def _derived_years_normalized(normalized: str, bands: list[BandClause]) -> tuple[int, int] | None:
    masked = _mask_spans(normalized, [(band.start, band.end) for band in bands])
    candidates: list[tuple[int, int]] = []  # (position, years)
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
    """Explicit seniority years in ``text``, or None if not stated."""
    if not text:
        return None
    normalized = _normalize(text)
    found = _derived_years_normalized(normalized, _find_bands(normalized))
    return found[0] if found else None


def check_band_consistency(text: str | None) -> list[BandViolation]:
    """Flag band clauses whose assigned days contradict the derived value.

    Fires only when a band clause, an explicit derived seniority, and an
    assigned day count in the band's sentence are all present, and the
    derived value falls outside [band_low, band_high). When another
    stated band contains the derived value and the derived mention is
    outside this band's sentence, this band is treated as a table row
    rather than the applied band and is not flagged.
    """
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
    """Flag drafts whose pay-category day counts miss the stated total.

    Returns [] when the total is unstated/unknown, fewer than two
    categories carry explicit counts, or the counts sum to the total.
    With ``include_bands=True``, band violations from
    ``check_band_consistency`` are appended (the total check keeps its
    existing silent conditions; band results are independent of the
    stated total).
    """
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


# --- premise-based expected split ------------------------------------------
#
# Catches the remaining observed miss: the draft assigns ALL additional days
# to full pay ("8 ngay nguyen luong; khong co ngay nao huong 70%") although
# the question premises (already used 15 days) plus the evidence caps
# (20 full-pay days, then 70% up to 30) imply a 5/3/0 split. The total
# check stays silent there (only one category carries a number), and the
# verifier judged the cap excerpt as supporting the claim. This check
# recomputes the expected split deterministically from explicit premises
# only: prior-used days in the directive, the additional-days total, and
# the caps stated in the evidence texts. Anything unstated -> no check.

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
    """Explicit already-used sick days stated in the directive, or None."""
    if not text:
        return None
    normalized = _normalize(text)
    for pattern in _PRIOR_USED_PATTERNS:
        match = pattern.search(normalized)
        if match:
            return int(match.group(1))
    return None


def extract_pay_caps(texts: list[str]) -> tuple[int | None, int | None]:
    """(full-pay cap, second-tier cap) stated in evidence texts."""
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
    """Deterministic split of ``additional_days`` given prior usage + caps."""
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
    """Expected split from explicit premises, or None when any premise is
    unstated (prior used / additional total / full-pay cap)."""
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
    # Scan per-prefix with overlapping windows: one regex match would
    # swallow a second "khong co ngay nao" claim inside its own window.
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
    """Flag drafts whose stated allocation contradicts the expected split.

    Only categories the draft actually states (numerically or as an
    explicit "no days" claim) are compared; unstated categories stay
    silent so a lone remainder statement is never flagged.
    """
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


# --- money-premise check (salary grade + seniority + KPI bonus) ----------
#
# Same failure family as the day-allocation premise check, for money:
# the draft grouped correctly but computed on the wrong base (used the
# pre-seniority grade salary as if it already included the seniority
# uplift, then applied the KPI percentage to that wrong base). The
# expected amounts are recomputed deterministically from explicit
# premises only: grade stated in the directive, grade salary table and
# seniority-uplift rule in the evidence, seniority years in the directive,
# and the KPI grade letter + bonus percentage from the directive/evidence.
# Anything unstated -> that component is not checked.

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
    """Expected base/bonus/total from explicit premises, or None.

    Requires: salary grade in the directive, that grade's salary in the
    evidence, seniority years in the directive, and the seniority-uplift
    threshold/percentage in the evidence. KPI grade + percentage are
    optional (bonus/total stay None without them).
    """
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
    """Flag drafts whose stated money amounts contradict the expected ones.

    Only amounts the draft actually states (money figure near the base /
    KPI-bonus / total label) are compared; unstated components stay silent.
    """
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
