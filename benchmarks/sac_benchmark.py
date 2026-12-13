"""Live benchmark: native SaC loop vs simple-RAG forced routing.

Runs every question in ``questions.json`` through the real
``ChatStreamService`` (real DB rows, real Qdrant retrieval, real sandbox,
real BYOK key) twice — once with the simple-RAG router forced on, once
forced off (full SaC native loop) — and scores answers by contract-level
checks (required keywords/numbers, citations present, honest refusal).

Usage (from backend/):
    .\\.venv\\Scripts\\python.exe benchmarks\\sac_benchmark.py --only q05_compute_sum_mean
    .\\.venv\\Scripts\\python.exe benchmarks\\sac_benchmark.py            # full run
    .\\.venv\\Scripts\\python.exe benchmarks\\sac_benchmark.py --outdir benchmarks/results/<id> --resume

Results are checkpointed per run to results.jsonl (safe to interrupt and
resume); report.md is generated from the checkpoint file.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

os.environ.setdefault("APP_DEBUG", "false")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sqlalchemy import select  # noqa: E402

import app.services.chat.stream as stream_module  # noqa: E402
from app.core.database import SessionLocal  # noqa: E402
from app.models.chat_session import ChatSession  # noqa: E402
from app.models.project import Project  # noqa: E402
from app.models.user import User  # noqa: E402
from app.repositories.user_llm_key import UserLLMKeyRepository  # noqa: E402
from app.schemas.dto.chat import ChatStreamRequest  # noqa: E402
from app.services.chat.semantic_cache import semantic_cache  # noqa: E402
from app.services.chat.stream import ChatStreamService  # noqa: E402

HERE = Path(__file__).resolve().parent
_FORCE_MODE: dict[str, str | None] = {"mode": None}
_LAST_PREPARE_AT = 0.0

REFUSAL_PATTERNS = [
    r"chưa thể xác minh",
    r"không thể xác minh",
    r"could not verify",
    r"không tìm thấy.*(tài liệu|trong sách)",
    r"không có trong (tài liệu|sách)",
    r"tài liệu không đề cập",
    r"không đề cập đến",
    r"chưa đủ thông tin",
    r"not (?:enough|sufficient) information",
    r"does not (?:cover|mention|discuss)",
]
ABSENCE_PHRASES = [
    "không có",
    "không đề cập",
    "chưa đề cập",
    "không dạy",
    "không trình bày",
    "không thấy",
    "does not cover",
    "not covered",
]


def _install_force_switch() -> None:
    """Force simple_rag on/off per run and neutralize the semantic cache
    so a question cannot be answered from the other mode's cached entry."""
    stream_module.should_use_simple_rag = (
        lambda question, history=None: _FORCE_MODE["mode"] == "simple"
    )
    semantic_cache.get_or_lock = AsyncMock(return_value=(None, False))  # type: ignore[method-assign]
    semantic_cache.release_lock_async = AsyncMock(return_value=None)  # type: ignore[method-assign]
    stream_module.save_semantic_cache = SimpleNamespace(delay=MagicMock())


def _refusal_detected(content: str) -> bool:
    text = (content or "").lower()
    return any(re.search(p, text) for p in REFUSAL_PATTERNS)


def _score(spec: dict, content: str, citations: list, completed: bool, error_code: str | None) -> dict:
    text_lower = (content or "").lower()
    groups = spec.get("must_contain_any") or []
    group_hits = [
        any(str(alt).lower() in text_lower for alt in group) for group in groups
    ]
    refusal = _refusal_detected(content)
    absence = "fastapi" in text_lower and any(p in text_lower for p in ABSENCE_PHRASES)
    citations_ok = (len(citations) >= 1) if spec.get("expect_citations") else True

    if not completed:
        verdict = "error"
    elif spec.get("expect_refusal"):
        verdict = "pass" if refusal else "fail"
    elif spec.get("expect_absence"):
        verdict = "pass" if absence and all(group_hits) else "fail"
    elif refusal and spec.get("expect_citations"):
        verdict = "fail"
    elif all(group_hits) and citations_ok:
        verdict = "pass"
    else:
        verdict = "fail"

    return {
        "verdict": verdict,
        "groups_total": len(groups),
        "groups_hit": sum(group_hits),
        "refusal_detected": refusal,
        "absence_detected": absence,
        "citations_ok": citations_ok,
        "error_code": error_code,
    }


async def _run_one(service, user, session_id, key_id, *, qid, mode, spec, parent_id):
    global _LAST_PREPARE_AT
    gap = time.monotonic() - _LAST_PREPARE_AT
    if gap < 3.5:
        await asyncio.sleep(3.5 - gap)
    _LAST_PREPARE_AT = time.monotonic()
    _FORCE_MODE["mode"] = mode

    payload = ChatStreamRequest(
        session_id=session_id,
        parent_id=parent_id,
        message=spec["question"],
        client_request_id=f"bench-{qid}-{mode}-{uuid.uuid4().hex[:8]}",
        llm_key_id=key_id,
    )
    started = time.perf_counter()
    prepared = await service.prepare_stream(payload, user)
    ttft_s: float | None = None
    done_payload: dict | None = None
    error_payload: dict | None = None
    content_parts: list[str] = []
    event_log: list[dict] = []
    async for event in service.stream_events(prepared, _never_disconnected):
        event_log.append({"event": event["event"], "data": str(event.get("data") or "")[:600]})
        if event["event"] == "message.delta" and ttft_s is None:
            ttft_s = time.perf_counter() - started
        data = json.loads(event["data"]) if event.get("data") else {}
        if event["event"] == "message.delta":
            content_parts.append(str(data.get("content") or ""))
        elif event["event"] == "message.done":
            done_payload = data
        elif event["event"] == "error":
            error_payload = data
    duration_s = time.perf_counter() - started

    completed = done_payload is not None
    content = str((done_payload or {}).get("content") or "".join(content_parts))
    citations = (done_payload or {}).get("citations") or []
    error_code = (error_payload or {}).get("code") if error_payload else None
    scoring = _score(spec, content, citations, completed, error_code)
    return {
        "question_id": qid,
        "mode_requested": mode,
        "mode_actual": (done_payload or error_payload or {}).get("execution_mode"),
        "completed": completed,
        "error_code": error_code,
        "duration_s": round(duration_s, 2),
        "ttft_s": round(ttft_s, 2) if ttft_s is not None else None,
        "citations_count": len(citations),
        "citation_pages": [c.get("page_number") for c in citations],
        "content": content,
        "events": event_log,
        **scoring,
        "assistant_message_id": str(prepared.assistant_message_id),
    }


async def _never_disconnected() -> bool:
    return False


def _load_questions() -> list[dict]:
    data = json.loads((HERE / "questions.json").read_text(encoding="utf-8"))
    return data["questions"]


def _expand_runs(questions: list[dict], modes_filter: list[str]) -> list[dict]:
    """Flatten questions into executable (question, mode, spec, parent_from) runs."""
    runs: list[dict] = []
    for q in questions:
        if "turns" in q:
            for i, turn in enumerate(q["turns"]):
                spec = {
                    "question": turn["question"],
                    "expect_citations": turn.get("expect_citations", False),
                    "must_contain_any": turn.get("must_contain_any") or [],
                }
                runs.append(
                    {
                        "qid": f"{q['id']}_t{i + 1}",
                        "mode": "sac",
                        "spec": spec,
                        "depends_on_prev": i > 0,
                        "group": q["id"],
                    }
                )
            continue
        for mode in q.get("modes", modes_filter):
            if mode not in modes_filter:
                continue
            runs.append(
                {"qid": q["id"], "mode": mode, "spec": q, "depends_on_prev": False, "group": q["id"]}
            )
    return runs


def _write_report(outdir: Path, records: list[dict], meta: dict) -> Path:
    lines = [
        "# SaC vs Simple-RAG benchmark report",
        "",
        f"- Corpus: {meta.get('corpus')}",
        f"- Started: {meta.get('started_at')}",
        f"- Session: `{meta.get('session_id')}` (project `{meta.get('project_name')}`)",
        f"- User: {meta.get('user_email')}",
        "",
        "Modes were forced per run (simple_rag router on/off); the semantic",
        "cache was disabled in-process so modes cannot answer from each",
        "other's cached entries. Verdicts are keyword/citation/refusal",
        "heuristics — read the full contents below for manual review.",
        "",
    ]
    modes = sorted({r["mode_requested"] for r in records})
    for mode in modes:
        subset = [r for r in records if r["mode_requested"] == mode]
        passed = sum(1 for r in subset if r["verdict"] == "pass")
        durs = [r["duration_s"] for r in subset]
        ttfts = [r["ttft_s"] for r in subset if r["ttft_s"] is not None]
        lines += [
            f"## Mode: {mode} — {passed}/{len(subset)} pass",
            "",
            f"- avg duration: {sum(durs) / max(len(durs), 1):.1f}s | "
            f"avg TTFT: {sum(ttfts) / max(len(ttfts), 1):.1f}s | "
            f"avg citations: {sum(r['citations_count'] for r in subset) / max(len(subset), 1):.1f}",
            "",
        ]
    lines += [
        "| Question | Mode | Verdict | Dur(s) | TTFT(s) | Citations | Actual mode |",
        "|---|---|---|---:|---:|---:|---|",
    ]
    for r in records:
        lines.append(
            f"| {r['question_id']} | {r['mode_requested']} | {r['verdict']} | "
            f"{r['duration_s']} | {r['ttft_s']} | {r['citations_count']} {r['citation_pages']} | {r['mode_actual']} |"
        )
    lines.append("")
    for r in records:
        lines += [
            f"### {r['question_id']} [{r['mode_requested']}] — {r['verdict']}",
            "",
            f"- groups hit: {r['groups_hit']}/{r['groups_total']} | refusal: {r['refusal_detected']} | "
            f"absence: {r['absence_detected']} | error: {r['error_code']}",
            "",
            "```text",
            (r["content"] or "")[:2000],
            "```",
            "",
        ]
    report = outdir / "report.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    return report


async def main_async(args) -> int:
    _install_force_switch()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    meta_path = outdir / "meta.json"
    jsonl_path = outdir / "results.jsonl"

    db = SessionLocal()
    try:
        user = db.scalars(select(User).where(User.email == args.email)).first()
        if user is None:
            print(f"user not found: {args.email}")
            return 2
        project = None
        if args.project_id:
            candidate = db.get(Project, uuid.UUID(args.project_id))
            if candidate is not None and not getattr(candidate, "is_deleted", False):
                project = candidate
        if project is None:
            project = db.scalars(
                select(Project).where(
                    Project.owner_user_id == user.id,
                    Project.name == args.project,
                    Project.is_deleted.is_(False),
                )
            ).first()
        if project is None:
            print(f"project not found: {args.project}")
            return 2
        keys = [k for k in UserLLMKeyRepository(db).list_for_user(user.id) if k.is_active]
        key = next((k for k in keys if k.is_default), keys[0] if keys else None)
        if key is None:
            print("no active BYOK key")
            return 2

        if args.resume and meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            session_id = uuid.UUID(meta["session_id"])
            print(f"resuming session {session_id} in {outdir}")
        else:
            session_id = uuid.uuid4()
            session = ChatSession(
                id=session_id,
                user_id=user.id,
                project_id=project.id,
                title=f"[Benchmark] SaC vs SimpleRAG {datetime.now(timezone.utc):%Y-%m-%d %H:%M}",
                llm_key_id=key.id,
            )
            db.add(session)
            db.commit()
            meta = {
                "session_id": str(session_id),
                "project_name": project.name,
                "project_id": str(project.id),
                "user_email": args.email,
                "started_at": datetime.now(timezone.utc).isoformat(),
                "corpus": "Python Programming (project 'python')",
            }
            meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"created session {session_id} in project {project.name}")
    finally:
        db.close()

    done_keys: set[tuple[str, str]] = set()
    records: list[dict] = []
    if jsonl_path.exists():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            records.append(rec)
            done_keys.add((rec["question_id"], rec["mode_requested"]))

    service = ChatStreamService(db=SessionLocal(), session_factory=SessionLocal)
    questions = _load_questions()
    if args.only:
        wanted = {s.strip() for s in args.only.split(",") if s.strip()}
        questions = [q for q in questions if q["id"] in wanted]
    runs = _expand_runs(questions, args.modes)
    parent_by_group: dict[str, str | None] = {}

    for run in runs:
        key_tuple = (run["qid"], run["mode"])
        if key_tuple in done_keys:
            print(f"skip {run['qid']} [{run['mode']}] (already recorded)")
            parent_by_group[run["group"]] = next(
                (r["assistant_message_id"] for r in reversed(records) if r["question_id"] == run["qid"]),
                parent_by_group.get(run["group"]),
            )
            continue
        parent_id = None
        if run["depends_on_prev"]:
            parent_raw = parent_by_group.get(run["group"])
            parent_id = uuid.UUID(parent_raw) if parent_raw else None
        print(f"run {run['qid']} [{run['mode']}] ...", flush=True)
        try:
            record = await _run_one(
                service,
                user,
                session_id,
                key.id,
                qid=run["qid"],
                mode=run["mode"],
                spec=run["spec"],
                parent_id=parent_id,
            )
        except Exception as exc:  # keep the benchmark going; record the failure
            record = {
                "question_id": run["qid"],
                "mode_requested": run["mode"],
                "mode_actual": None,
                "completed": False,
                "error_code": f"{type(exc).__name__}: {exc}"[:300],
                "duration_s": 0,
                "ttft_s": None,
                "citations_count": 0,
                "citation_pages": [],
                "content": "",
                "verdict": "error",
                "groups_total": len(run["spec"].get("must_contain_any") or []),
                "groups_hit": 0,
                "refusal_detected": False,
                "absence_detected": False,
                "citations_ok": False,
                "assistant_message_id": None,
            }
            print(f"  ERROR {record['error_code']}", flush=True)
        records.append(record)
        done_keys.add(key_tuple)
        if record.get("assistant_message_id"):
            parent_by_group[run["group"]] = record["assistant_message_id"]
        with jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(
            f"  -> {record['verdict']} dur={record['duration_s']}s "
            f"ttft={record['ttft_s']} cit={record['citations_count']} actual={record['mode_actual']}",
            flush=True,
        )

    report = _write_report(outdir, records, meta)
    print(f"report written: {report}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--email", default=os.environ.get("BENCH_USER_EMAIL", "vyxv113@gmail.com"))
    parser.add_argument("--project", default="python")
    parser.add_argument(
        "--project-id",
        default="08738bce-565d-4d2b-af7b-885302334fda",
        help="project UUID (default: the 'python' project); falls back to --project name",
    )
    parser.add_argument("--only", default="", help="comma-separated question ids")
    parser.add_argument("--modes", default="sac,simple", help="comma-separated: sac,simple")
    parser.add_argument(
        "--outdir",
        default=str(HERE / "results" / datetime.now(timezone.utc).strftime("bench-%Y%m%d-%H%M%S")),
    )
    parser.add_argument("--resume", action="store_true", help="reuse session + skip recorded runs in --outdir")
    args = parser.parse_args()
    args.modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
