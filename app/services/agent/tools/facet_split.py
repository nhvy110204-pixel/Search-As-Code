from __future__ import annotations

import re

_CANDIDATE_RE = re.compile(
    r"\(\s*(?P<paren_num>\d{1,2})\s*\)"
    r"|\(\s*(?P<paren_alpha>[A-Za-z])\s*\)"
    r"|(?P<bare_num>\d{1,2})[.)](?=\s|$)"
)


_CLAUSE_BOUNDARY = frozenset(".!?;:\n\r…。！？")

_OPENING = frozenset("\"'“‘«(['")

_AFTER_PAREN = frozenset(" \t\r\n.:;)")


def _preceding_nonspace(text: str, pos: int) -> str:
    idx = pos - 1
    while idx >= 0 and text[idx] in " \t":
        idx -= 1
    return text[idx] if idx >= 0 else ""


def _candidates(text: str) -> list[tuple[int, int, str, int]]:
    out: list[tuple[int, int, str, int]] = []
    for match in _CANDIDATE_RE.finditer(text):
        start, end = match.start(), match.end()
        preceding = _preceding_nonspace(text, start)
        if match.group("bare_num") is not None:
            if preceding not in _CLAUSE_BOUNDARY and preceding not in _OPENING and preceding != "":
                continue
            out.append((start, end, "num", int(match.group("bare_num"))))
            continue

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

    if segment[:1] in (":", ";", "."):
        segment = segment[1:].strip()
    return segment


def split_facets(directive: str) -> list[str]:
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


split_directive_facets = split_facets


def _strip_diacritics(text: str) -> str:
    import unicodedata

    lowered = (text or "").replace("đ", "d").replace("Đ", "D").casefold()
    return "".join(
        ch for ch in unicodedata.normalize("NFD", lowered)
        if unicodedata.category(ch) != "Mn"
    )


_TOTAL_PHRASES = (
    "tong thu nhap",
    "tong cong",
    "tong so",
    "tong luong",
    "tong tien",
    "tong thu",
)


def facet_groups_for_split(facets: list[str]) -> list[str]:
    if len(facets) < 2:
        return [""] * len(facets)
    for facet in facets[1:]:
        normalized = _strip_diacritics(facet)
        if any(phrase in normalized for phrase in _TOTAL_PHRASES):
            return ["derived-total"] * len(facets)
    return [""] * len(facets)


__all__ = ["facet_groups_for_split", "split_directive_facets", "split_facets"]
