"""Deterministic splitting of a directive into facets by explicit labels.

Pure code, no LLM: recognises the label forms seen in real directives --
``(1) (2) (3)``, ``1. 2. 3.`` / ``1) 2)`` at the start of a clause, and
``(a) (b)`` -- and returns the labelled parts in order. Anything else
(unlabelled questions, dates like ``01/01/2019``, counts like ``3 ngày
làm việc``, decimals like ``Điều 3.1``) returns ``[]`` so callers fall
back to the LLM planner.

A split needs at least two labels forming one consecutive sequence
(``1, 2, 3`` or ``a, b, c``); a lone label never splits. Text before the
first label (a preamble such as "the two documents define X differently:")
is dropped -- the full directive still travels alongside the facets.
"""

from __future__ import annotations

import re

_CANDIDATE_RE = re.compile(
    r"\(\s*(?P<paren_num>\d{1,2})\s*\)"
    r"|\(\s*(?P<paren_alpha>[A-Za-z])\s*\)"
    r"|(?P<bare_num>\d{1,2})[.)](?=\s|$)"
)

#: Characters that may precede a bare ``1.`` label (clause starts).
_CLAUSE_BOUNDARY = frozenset(".!?;:\n\r…。！？")
#: Opening quotes/brackets that may directly precede a label.
_OPENING = frozenset("\"'“‘«(['")
#: Characters allowed directly after a parenthesised label.
_AFTER_PAREN = frozenset(" \t\r\n.:;)")


def _preceding_nonspace(text: str, pos: int) -> str:
    """Last non-(space/tab) char before ``pos`` ('' at string start)."""
    idx = pos - 1
    while idx >= 0 and text[idx] in " \t":
        idx -= 1
    return text[idx] if idx >= 0 else ""


def _candidates(text: str) -> list[tuple[int, int, str, int]]:
    """Explicit label matches as ``(start, end, family, value)``.

    ``family`` is ``"num"`` (value = the integer) or ``"alpha"`` (value =
    ``ord`` of the lower-cased letter). Bare numbers must sit at a clause
    start, which rejects date fragments (``01/01/2019``), decimals
    (``3.1`` -- also rejected by the whitespace lookahead) and counts
    (``3 ngày`` -- no ``.``/``)`` after the number).
    """
    out: list[tuple[int, int, str, int]] = []
    for match in _CANDIDATE_RE.finditer(text):
        start, end = match.start(), match.end()
        preceding = _preceding_nonspace(text, start)
        if match.group("bare_num") is not None:
            if preceding not in _CLAUSE_BOUNDARY and preceding not in _OPENING and preceding != "":
                continue
            out.append((start, end, "num", int(match.group("bare_num"))))
            continue
        # Parenthesised labels: must start a token (not glued to a word)
        # and end at whitespace / a separator.
        if start > 0 and text[start - 1] not in " \t\r\n" and preceding not in _CLAUSE_BOUNDARY:
            continue
        if end < len(text) and text[end] not in _AFTER_PAREN:
            continue
        if match.group("paren_num") is not None:
            out.append((start, end, "num", int(match.group("paren_num"))))
        else:
            out.append((start, end, "alpha", ord(match.group("paren_alpha").lower())))
    return out


def _best_consecutive_run(
    cands: list[tuple[int, int, str, int]],
) -> list[tuple[int, int, str, int]]:
    """Longest run of consecutive values (earliest wins ties), len < 2 -> []."""
    runs: list[list[tuple[int, int, str, int]]] = []
    current: list[tuple[int, int, str, int]] = []
    for cand in cands:
        if current and cand[3] == current[-1][3] + 1:
            current.append(cand)
        else:
            if current:
                runs.append(current)
            current = [cand]
    if current:
        runs.append(current)
    runs = [run for run in runs if len(run) >= 2]
    if not runs:
        return []
    return max(runs, key=lambda run: (len(run), -run[0][0]))


def _clean_segment(raw: str) -> str:
    segment = raw.strip()
    # Drop one separator left behind by label punctuation ("(1): ...").
    if segment[:1] in (":", ";", "."):
        segment = segment[1:].strip()
    return segment


def split_facets(directive: str) -> list[str]:
    """Split ``directive`` on explicit labels; ``[]`` when there are none.

    Only a valid run of >= 2 consecutive labels of one family splits;
    every resulting segment must be non-empty.
    """
    text = directive or ""
    if not text.strip():
        return []
    cands = _candidates(text)
    if len(cands) < 2:
        return []
    best: list[tuple[int, int, str, int]] = []
    for family in ("num", "alpha"):
        run = _best_consecutive_run([c for c in cands if c[2] == family])
        if len(run) >= 2 and (not best or run[0][0] < best[0][0]):
            best = run
    if len(best) < 2:
        return []
    segments: list[str] = []
    for idx, (_start, end, _family, _value) in enumerate(best):
        seg_end = best[idx + 1][0] if idx + 1 < len(best) else len(text)
        segment = _clean_segment(text[end:seg_end])
        if not segment:
            return []
        segments.append(segment)
    return segments


#: Alias matching the module name, for callers that prefer it.
split_directive_facets = split_facets


def _strip_diacritics(text: str) -> str:
    import unicodedata

    lowered = (text or "").replace("đ", "d").replace("Đ", "D").casefold()
    return "".join(
        ch for ch in unicodedata.normalize("NFD", lowered)
        if unicodedata.category(ch) != "Mn"
    )


#: Facet phrases asking for a total derived from the sibling facets'
#: answers (e.g. "total income = base salary + KPI bonus"). Such a facet
#: cannot be composed independently: without its siblings' results it can
#: only restate the rule or go missing.
_TOTAL_PHRASES = (
    "tong thu nhap",
    "tong cong",
    "tong so",
    "tong luong",
    "tong tien",
    "tong thu",
)


def facet_groups_for_split(facets: list[str]) -> list[str]:
    """Group ids for deterministically split facets.

    When a later facet asks for a total derived from the earlier facets,
    every facet shares one group id so the pipeline composes them as a
    single facet (same mechanism as shared-total day allocations).
    Otherwise all groups are empty (independent facets, unchanged).
    """
    if len(facets) < 2:
        return [""] * len(facets)
    for facet in facets[1:]:
        normalized = _strip_diacritics(facet)
        if any(phrase in normalized for phrase in _TOTAL_PHRASES):
            return ["derived-total"] * len(facets)
    return [""] * len(facets)


__all__ = ["facet_groups_for_split", "split_directive_facets", "split_facets"]
