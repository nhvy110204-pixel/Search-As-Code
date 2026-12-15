"""Grader thuần (không gọi LLM) cho bộ câu chuẩn ``tests/eval_golden/questions.json``.

Mỗi câu khai báo các facet kỳ vọng; grader chấm từng facet độc lập
pass/fail và điểm câu = mọi facet đạt. Facet types:

- ``regex``: pattern (viết trên text đã bỏ dấu) phải khớp.
- ``forbid_regex``: pattern không được khớp (bắt lỗi đã quan sát thật,
  ví dụ gán 70% cho 9 ngày, hạn chót Thứ Hai ở câu 3).
- ``citation``: text gốc phải chứa >= ``min_count`` marker dạng ``[n]``.
- ``contains``: chuỗi (đã bỏ dấu ở cả hai phía) phải xuất hiện.
- ``tokens``: mọi token liệt kê phải thuộc tập ``_facet_tokens`` của đáp án.

Bỏ dấu: tái dùng thuật toán của ``app.sdk.utils._facet_tokens`` (thay
``đ``->``d``, NFD rồi bỏ ký tự category Mn). ``normalize_text`` ở đây dùng
đúng các bước đó nhưng giữ nguyên thứ tự từ và không lọc stopword/độ dài,
để regex theo cụm ("thu hai den thu sau", "khong phai ...") còn dùng được;
facet ``tokens`` gọi trực tiếp ``_facet_tokens`` đã import.

Module này import được độc lập (không chạy main) để unit test dùng.
Chạy trực tiếp file này sẽ in usage ngắn.
"""

from __future__ import annotations

import re
import sys
import unicodedata
from pathlib import Path
from typing import Any

# Khi chạy như `python scripts/eval_golden.py` / import từ test, backend
# root có thể chưa nằm trong sys.path (giống các script hiện có).
_BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(_BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(_BACKEND_ROOT))

try:
    from app.sdk.utils import _facet_tokens
except Exception:  # pragma: no cover - dự phòng khi chạy ngoài backend root
    def _facet_tokens(text: str) -> list[str]:  # type: ignore[no-redef]
        lowered = (text or "").replace("đ", "d").replace("Đ", "D").casefold()
        decomposed = unicodedata.normalize("NFD", lowered)
        stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
        return re.findall(r"[a-z0-9]+", stripped)


_NON_MATCHABLE = re.compile(r"[^a-z0-9%]+")
_CITATION_RE = re.compile(r"\[\d+\]")


def normalize_text(text: str) -> str:
    """Bỏ dấu tiếng Việt + chữ thường, giữ chữ/số/% và thứ tự từ.

    Cùng thuật toán bỏ dấu với ``app.sdk.utils._facet_tokens`` nhưng giữ
    stopword và mọi token để regex theo cụm còn áp dụng được. Dấu câu và
    ký tự ngoài [a-z0-9%] được thay bằng khoảng trắng, gộp khoảng trắng.
    """
    lowered = (text or "").replace("đ", "d").replace("Đ", "D").casefold()
    decomposed = unicodedata.normalize("NFD", lowered)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return " ".join(_NON_MATCHABLE.sub(" ", stripped).split())


def _facet_result(facet: dict[str, Any], passed: bool, detail: str) -> dict[str, Any]:
    return {
        "id": facet.get("id", ""),
        "type": facet.get("type", ""),
        "description": facet.get("description", ""),
        "passed": passed,
        "detail": detail,
    }


def grade_facet(facet: dict[str, Any], answer: str, normalized: str) -> dict[str, Any]:
    ftype = facet.get("type", "")
    desc = facet.get("description") or facet.get("id") or ftype

    if ftype == "regex":
        pattern = facet.get("pattern", "")
        try:
            matched = re.search(pattern, normalized) is not None
        except re.error as exc:
            return _facet_result(facet, False, f"pattern regex không hợp lệ ({exc}): {desc}")
        return _facet_result(facet, matched, "" if matched else f"Không khớp kỳ vọng: {desc}")

    if ftype == "forbid_regex":
        pattern = facet.get("pattern", "")
        try:
            matched = re.search(pattern, normalized) is not None
        except re.error as exc:
            return _facet_result(facet, False, f"pattern regex không hợp lệ ({exc}): {desc}")
        return _facet_result(facet, not matched, "" if not matched else f"Xuất hiện mẫu bị cấm: {desc}")

    if ftype == "citation":
        min_count = int(facet.get("min_count", 1))
        found = len(_CITATION_RE.findall(answer or ""))
        passed = found >= min_count
        detail = "" if passed else (
            f"Thiếu marker trích dẫn [n]: cần >= {min_count}, thấy {found}. {desc}"
        )
        return _facet_result(facet, passed, detail)

    if ftype == "contains":
        needle = normalize_text(str(facet.get("value", "")))
        passed = bool(needle) and needle in normalized
        return _facet_result(facet, passed, "" if passed else f"Thiếu cụm bắt buộc '{facet.get('value', '')}': {desc}")

    if ftype == "tokens":
        wanted = set(_facet_tokens(" ".join(str(t) for t in facet.get("tokens", []))))
        have = set(_facet_tokens(answer))
        missing = sorted(wanted - have)
        passed = not missing
        detail = "" if passed else f"Thiếu token bắt buộc: {', '.join(missing)}. {desc}"
        return _facet_result(facet, passed, detail)

    return _facet_result(facet, False, f"Loại facet không hỗ trợ '{ftype}': {desc}")


def grade_answer(question: dict[str, Any], answer: str) -> dict[str, Any]:
    """Chấm một câu: trả kết quả theo từng facet + ``passed`` = mọi facet đạt."""
    normalized = normalize_text(answer or "")
    facet_results = [
        grade_facet(facet, answer or "", normalized)
        for facet in question.get("facets", [])
    ]
    return {
        "question_id": question.get("id", ""),
        "passed": bool(facet_results) and all(r["passed"] for r in facet_results),
        "facets_passed": sum(1 for r in facet_results if r["passed"]),
        "facets_total": len(facet_results),
        "facets": facet_results,
    }


def grade_report(questions: list[dict[str, Any]], answers: dict[str, str]) -> dict[str, Any]:
    """Chấm nhiều câu từ map {question_id: answer_text}."""
    results = []
    for question in questions:
        qid = question.get("id", "")
        answer = answers.get(qid, "")
        graded = grade_answer(question, answer)
        graded["answer_present"] = bool(answer.strip())
        if not answer.strip():
            graded["passed"] = False
        results.append(graded)

    facets_total = sum(r["facets_total"] for r in results)
    facets_passed = sum(r["facets_passed"] for r in results)
    return {
        "total": len(results),
        "passed": sum(1 for r in results if r["passed"]),
        "failed": sum(1 for r in results if not r["passed"]),
        "facets_passed": facets_passed,
        "facets_total": facets_total,
        "facet_pass_rate": round(facets_passed / facets_total, 4) if facets_total else 0.0,
        "results": results,
    }


def load_questions(path: str | Path) -> list[dict[str, Any]]:
    import json

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    questions = data.get("questions") if isinstance(data, dict) else data
    if not isinstance(questions, list) or not questions:
        raise ValueError(f"Không có câu hỏi nào trong {path}")
    return questions


if __name__ == "__main__":
    print(__doc__)
    print("Module grader: import grade_answer/grade_report/load_questions để chấm đáp án mẫu;")
    print("runner sống qua HTTP nằm ở scripts/eval_golden.py.")
