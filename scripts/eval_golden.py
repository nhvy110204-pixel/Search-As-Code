"""Runner chạy sống bộ câu chuẩn golden qua HTTP (chat/stream SSE).

Endpoint thật được dùng đúng như frontend:
- POST /api/v1/auth/login            {identifier, password} -> access_token
- GET  /api/v1/projects/             (khi thiếu EVAL_PROJECT_ID: tìm theo tên)
- POST /api/v1/chat-sessions/        {project_id} -> session mới cho từng câu
- POST /api/v1/chat/stream          {session_id, message} -> SSE text/event-stream

Cấu hình qua env (CLI ghi đè env):
- EVAL_API_BASE     mặc định http://127.0.0.1:8000
- EVAL_TOKEN        bearer token có sẵn, HOẶC đăng nhập bằng
- EVAL_EMAIL        email/username (fallback: EVAL_IDENTIFIER, EVAL_USERNAME)
- EVAL_PASSWORD
- EVAL_PROJECT_ID   project chứa 2 PDF fixture; thiếu thì tìm theo
- EVAL_PROJECT_NAME mặc định "Test SaC - Chinh sach van hanh 2026"
- EVAL_TIMEOUT_SECONDS mặc định 600 cho mỗi lượt stream
- EVAL_LLM_KEY_ID  llm_key_id gửi kèm chat/stream (đúng khóa browser đang
  chọn cho phiên). Không đặt: backend tự chọn BYOK mới nhất/active của
  tài khoản — có thể là provider khác hẳn model mong đợi.

Thiếu xác thực/project sẽ báo lỗi rõ "chưa cấu hình ..." và thoát mã 2,
không bịa kết quả. Thoát mã: 0 = mọi câu đạt, 1 = có câu fail/lỗi,
2 = thiếu cấu hình trước khi chạy.

Ví dụ (từ thư mục backend/):
  set EVAL_TOKEN=...
  set EVAL_PROJECT_ID=...
  .venv\\Scripts\\python.exe scripts\\eval_golden.py --only q2b_sick_15_plus_8
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

_BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(_BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(_BACKEND_ROOT))

from scripts.eval_grader import grade_answer, load_questions  # noqa: E402

DEFAULT_QUESTIONS = _BACKEND_ROOT / "tests" / "eval_golden" / "questions.json"
DEFAULT_OUT_DIR = _BACKEND_ROOT / "eval_reports"
DEFAULT_PROJECT_NAME = "Test SaC - Chinh sach van hanh 2026"

EXIT_OK = 0
EXIT_FAIL = 1
EXIT_CONFIG = 2


class EvalConfigError(RuntimeError):
    """Thiếu cấu hình môi trường; thông điệp phải nêu rõ biến env còn thiếu."""


def _env(*names: str) -> str:
    for name in names:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return ""


def api_prefix(base: str) -> str:
    base = (base or "http://127.0.0.1:8000").rstrip("/")
    return base if base.endswith("/api/v1") else f"{base}/api/v1"


def _http_json(method: str, url: str, token: str | None, payload: Any = None,
               timeout: float = 60) -> Any:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Accept", "application/json")
    if data is not None:
        req.add_header("Content-Type", "application/json")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        snippet = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"HTTP {exc.code} khi gọi {method} {url}: {snippet}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Không kết nối được tới {url} ({exc.reason}). "
            "Kiểm tra backend đang chạy và EVAL_API_BASE đúng."
        ) from exc
    return json.loads(body) if body.strip() else {}


def resolve_token(api: str, cli_token: str, timeout: float) -> str:
    token = cli_token.strip() or _env("EVAL_TOKEN")
    if token:
        return token
    identifier = _env("EVAL_EMAIL", "EVAL_IDENTIFIER", "EVAL_USERNAME")
    password = _env("EVAL_PASSWORD")
    if identifier and password:
        data = _http_json(
            "POST", f"{api}/auth/login", None,
            {"identifier": identifier, "password": password}, timeout=timeout,
        )
        token = str(data.get("access_token") or "")
        if not token:
            raise EvalConfigError("Đăng nhập thành công nhưng response không có access_token.")
        return token
    raise EvalConfigError(
        "Chưa cấu hình xác thực cho eval: đặt env EVAL_TOKEN (bearer token), "
        "hoặc cả EVAL_EMAIL + EVAL_PASSWORD để runner đăng nhập qua "
        "POST /api/v1/auth/login. Chưa gọi API nào."
    )


def resolve_project_id(api: str, token: str, cli_project: str, timeout: float) -> str:
    project_id = cli_project.strip() or _env("EVAL_PROJECT_ID")
    if project_id:
        return project_id
    wanted_name = _env("EVAL_PROJECT_NAME") or DEFAULT_PROJECT_NAME
    try:
        data = _http_json("GET", f"{api}/projects/", token, timeout=timeout)
    except RuntimeError as exc:
        raise EvalConfigError(
            f"Thiếu EVAL_PROJECT_ID và không liệt kê được project để tự tìm "
            f"theo tên '{wanted_name}' ({exc}). Hãy đặt EVAL_PROJECT_ID."
        ) from exc
    items = data.get("items") if isinstance(data, dict) else data
    matches = [
        item for item in (items or [])
        if isinstance(item, dict) and str(item.get("name") or "") == wanted_name
    ]
    if len(matches) == 1 and matches[0].get("id"):
        print(f"[eval] Tự chọn project '{wanted_name}' = {matches[0]['id']} "
              "(thiếu EVAL_PROJECT_ID, khớp đúng 1 project theo tên).")
        return str(matches[0]["id"])
    raise EvalConfigError(
        f"Chưa cấu hình project: đặt env EVAL_PROJECT_ID (uuid của project "
        f"'{wanted_name}'), hoặc đảm bảo tài khoản có đúng 1 project tên đó. "
        f"Tìm thấy {len(matches)} project khớp tên."
    )


def create_session(api: str, token: str, project_id: str, timeout: float) -> str:
    data = _http_json(
        "POST", f"{api}/chat-sessions/", token,
        {"project_id": project_id}, timeout=timeout,
    )
    session_id = str(data.get("id") or "")
    if not session_id:
        raise RuntimeError(f"Tạo chat session không trả về id: {str(data)[:300]}")
    return session_id


def parse_sse_blocks(lines: Any) -> list[dict[str, str]]:
    """Parse luồng SSE dạng từng dòng 'event:'/'data:' thành list event dict."""
    events: list[dict[str, str]] = []
    current: dict[str, str] = {}

    def flush() -> None:
        if current.get("data") is not None or current.get("event"):
            events.append(dict(current))
            current.clear()

    for raw in lines:
        line = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
        line = line.rstrip("\r\n")
        if line == "":
            flush()
            continue
        if line.startswith(":"):
            continue  # ping/comment của sse-starlette
        if ":" in line:
            field, value = line.split(":", 1)
            value = value[1:] if value.startswith(" ") else value
        else:
            field, value = line, ""
        if field == "data":
            current["data"] = f"{current['data']}\n{value}" if "data" in current else value
        elif field in ("event", "id"):
            current[field] = value
    flush()
    return events


def _event_content(event: dict[str, str]) -> str:
    raw = event.get("data") or ""
    try:
        data = json.loads(raw)
    except (ValueError, TypeError):
        return raw if event.get("event") in (None, "delta", "message.delta") else ""
    if not isinstance(data, dict):
        return ""
    # Một số đường agent bọc payload trong data.data (JSON string) — xem
    # _delta_text_from_event phía server.
    inner = data.get("data")
    if isinstance(inner, str):
        try:
            inner_obj = json.loads(inner)
            if isinstance(inner_obj, dict):
                data = inner_obj
        except ValueError:
            pass
    content = data.get("content")
    if isinstance(content, str):
        return content
    delta = data.get("delta")
    if isinstance(delta, str):
        return delta
    if isinstance(delta, dict) and isinstance(delta.get("content"), str):
        return delta["content"]
    text = data.get("text")
    return text if isinstance(text, str) else ""


def collect_answer_text(events: list[dict[str, str]]) -> str:
    """Lấy toàn bộ text đáp án từ các SSE event đã thu.

    Ưu tiên event kết thúc chứa content đầy đủ (message.done/done);
    không có thì nối các delta/message.delta theo thứ tự.
    """
    full_text = ""
    parts: list[str] = []
    for event in events:
        name = (event.get("event") or "").strip()
        if name in ("message.done", "done", "complete", "message.completed"):
            content = _event_content(event)
            if content:
                full_text = content
        elif name in ("delta", "message.delta", ""):
            parts.append(_event_content(event))
    return full_text or "".join(parts)


def stream_message(api: str, token: str, session_id: str, message: str,
                   client_request_id: str, timeout: float,
                   llm_key_id: str = "") -> tuple[str, list[dict[str, str]]]:
    url = f"{api}/chat/stream"
    payload = {
        "session_id": session_id,
        "message": message,
        "client_request_id": client_request_id,
    }
    if llm_key_id:
        # Pin the same key the browser session uses; without it the backend
        # falls back to the account's newest active BYOK key, which may be
        # a different provider/model than the one under eval.
        payload["llm_key_id"] = llm_key_id
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), method="POST")
    req.add_header("Content-Type", "application/json")
    req.add_header("Accept", "text/event-stream")
    req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            events = parse_sse_blocks(resp)
    except urllib.error.HTTPError as exc:
        snippet = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"HTTP {exc.code} khi gọi chat/stream: {snippet}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Không kết nối được tới {url} ({exc.reason}).") from exc
    errors = [
        (e.get("data") or "")[:300] for e in events
        if (e.get("event") or "").strip() == "error"
    ]
    if errors:
        raise RuntimeError(f"Stream trả về event error: {errors[-1]}")
    return collect_answer_text(events), events


def run_question(api: str, token: str, project_id: str, question: dict[str, Any],
                 timeout: float, llm_key_id: str = "") -> dict[str, Any]:
    qid = question.get("id", "")
    setup_messages = [str(m) for m in question.get("setup", []) if str(m).strip()]
    started = time.perf_counter()
    events: list[dict[str, str]] = []

    if setup_messages and question.get("setup_new_session", True):
        # Memory xuyên phiên: nạp ngữ cảnh ở phiên riêng, hỏi ở phiên mới.
        setup_session = create_session(api, token, project_id, timeout)
        for idx, setup_text in enumerate(setup_messages):
            _, setup_events = stream_message(
                api, token, setup_session, setup_text,
                f"eval-golden-{qid}-setup-{idx}-{uuid.uuid4().hex[:12]}", timeout,
                llm_key_id=llm_key_id,
            )
            events.extend(setup_events)

    session_id = create_session(api, token, project_id, timeout)
    # client_request_id is the server idempotency key: it must be unique
    # per attempt (a fresh session with the same key reads as a different
    # request and gets HTTP 409 on re-runs).
    answer, question_events = stream_message(
        api, token, session_id, str(question.get("question", "")),
        f"eval-golden-{qid}-{uuid.uuid4().hex[:12]}", timeout,
        llm_key_id=llm_key_id,
    )
    events.extend(question_events)
    graded = grade_answer(question, answer)
    return {
        "question_id": qid,
        "title": question.get("title", ""),
        "session_id": session_id,
        "answer": answer,
        "latency_ms": round((time.perf_counter() - started) * 1000),
        "passed": graded["passed"],
        "facets_passed": graded["facets_passed"],
        "facets_total": graded["facets_total"],
        "facets": graded["facets"],
        "event_count": len(events),
    }


def print_result(result: dict[str, Any]) -> None:
    status = "PASS" if result["passed"] else "FAIL"
    print(f"[{status}] {result['question_id']} — {result.get('title', '')} "
          f"(facet {result['facets_passed']}/{result['facets_total']}, "
          f"{result['latency_ms']} ms)")
    for facet in result["facets"]:
        mark = "PASS" if facet["passed"] else "FAIL"
        suffix = f" — {facet['detail']}" if facet.get("detail") else ""
        print(f"    [{mark}] {facet['id']}: {facet.get('description', '')}{suffix}")


def main(argv: list[str] | None = None) -> int:
    # Windows consoles default to cp1252 and crash on Vietnamese titles.
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--only", default="", help="Chỉ chạy các id phân tách bằng dấu phẩy")
    parser.add_argument("--out", type=Path, default=None,
                        help="Đường dẫn JSON report (mặc định eval_reports/eval_golden_<timestamp>.json)")
    parser.add_argument("--base", default="", help="Override EVAL_API_BASE")
    parser.add_argument("--token", default="", help="Override EVAL_TOKEN")
    parser.add_argument("--project-id", default="", help="Override EVAL_PROJECT_ID")
    parser.add_argument("--timeout", type=float, default=0,
                        help="Timeout giây mỗi lượt stream (mặc định env EVAL_TIMEOUT_SECONDS=600)")
    parser.add_argument("--list", action="store_true",
                        help="Chỉ liệt kê bộ câu, không gọi mạng")
    parser.add_argument("--answer-file", type=Path, default=None,
                        help="Chấm offline từ file JSON {question_id: answer} thay vì gọi API")
    args = parser.parse_args(argv)

    questions = load_questions(args.questions)
    if args.only.strip():
        wanted = {qid.strip() for qid in args.only.split(",") if qid.strip()}
        questions = [q for q in questions if q.get("id") in wanted]
        missing = wanted - {q.get("id") for q in questions}
        if missing:
            print(f"[eval] Không tìm thấy câu id: {', '.join(sorted(missing))}", file=sys.stderr)
            return EXIT_CONFIG
    if args.list:
        for q in questions:
            print(f"{q.get('id')}\t{q.get('title', '')}\t{len(q.get('facets', []))} facet")
        return EXIT_OK

    timeout = args.timeout or float(_env("EVAL_TIMEOUT_SECONDS") or "600")
    api = api_prefix(args.base or _env("EVAL_API_BASE") or "http://127.0.0.1:8000")

    canned_answers: dict[str, str] | None = None
    if args.answer_file:
        raw = json.loads(args.answer_file.read_text(encoding="utf-8"))
        canned_answers = {str(k): str(v) for k, v in raw.items()}

    token = ""
    project_id = ""
    if canned_answers is None:
        try:
            token = resolve_token(api, args.token, timeout)
            project_id = resolve_project_id(api, token, args.project_id, timeout)
        except EvalConfigError as exc:
            print(f"[eval] Lỗi cấu hình: {exc}", file=sys.stderr)
            return EXIT_CONFIG

    results: list[dict[str, Any]] = []
    for question in questions:
        qid = question.get("id", "")
        try:
            if canned_answers is not None:
                answer = canned_answers.get(qid, "")
                graded = grade_answer(question, answer)
                result = {
                    "question_id": qid,
                    "title": question.get("title", ""),
                    "session_id": "",
                    "answer": answer,
                    "latency_ms": 0,
                    "passed": graded["passed"],
                    "facets_passed": graded["facets_passed"],
                    "facets_total": graded["facets_total"],
                    "facets": graded["facets"],
                    "event_count": 0,
                }
            else:
                result = run_question(
                    api, token, project_id, question, timeout,
                    llm_key_id=_env("EVAL_LLM_KEY_ID"),
                )
        except Exception as exc:  # lỗi 1 câu không dừng cả bộ
            result = {
                "question_id": qid,
                "title": question.get("title", ""),
                "session_id": "",
                "answer": "",
                "latency_ms": 0,
                "passed": False,
                "facets_passed": 0,
                "facets_total": len(question.get("facets", [])),
                "facets": [
                    {"id": f.get("id", ""), "type": f.get("type", ""),
                     "description": f.get("description", ""), "passed": False,
                     "detail": f"Chưa chấm được vì lỗi chạy: {exc}"}
                    for f in question.get("facets", [])
                ],
                "event_count": 0,
                "error": str(exc),
            }
        results.append(result)
        print_result(result)

    facets_total = sum(r["facets_total"] for r in results)
    facets_passed = sum(r["facets_passed"] for r in results)
    passed = sum(1 for r in results if r["passed"])
    out_path = args.out or (DEFAULT_OUT_DIR / f"eval_golden_{datetime.now():%Y%m%d_%H%M%S}.json")
    report = {
        "generated_at": datetime.now().astimezone().isoformat(),
        "api_base": api,
        "project_id": project_id,
        "questions_file": str(args.questions),
        "offline_answers_file": str(args.answer_file) if args.answer_file else None,
        "summary": {
            "total": len(results),
            "passed": passed,
            "failed": len(results) - passed,
            "facets_passed": facets_passed,
            "facets_total": facets_total,
            "facet_pass_rate": round(facets_passed / facets_total, 4) if facets_total else 0.0,
        },
        "results": results,
    }
    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except OSError as exc:
        print(f"[eval] Không ghi được report ra {out_path}: {exc}", file=sys.stderr)
        return EXIT_CONFIG
    print(f"\n[eval] Kết quả: {passed}/{len(results)} câu PASS "
          f"(facet {facets_passed}/{facets_total}). Report: {out_path}")
    return EXIT_OK if passed == len(results) and results else EXIT_FAIL


if __name__ == "__main__":
    sys.exit(main())
