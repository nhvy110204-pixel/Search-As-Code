"""Facet grouping (shared_total allocation facets) + numeric consistency.

Live failure guarded here: the plan split full-pay / 70% / unpaid sick
days into independent facets; each composed from its own evidence slice
and the assembled answer contradicted itself (7 full + 9 at 70% within
an additional 9 days). Facets sharing a ``group_id`` must now compose as
ONE merged facet, and a deterministic code check flags splits whose
parts miss the stated total.
"""
from __future__ import annotations

import json
import re
import uuid
from types import SimpleNamespace

import pytest

from app.schemas.dto.source import EvidenceRecord
from app.services.agent.tools.catalog import build_default_registry
from app.services.agent.tools.contract import ToolContext
from app.services.agent.tools.facet_pipeline import FacetPipeline, group_facets
from app.services.agent.tools.numeric_consistency import (
    check_numeric_consistency,
    extract_allocations,
    extract_total_days,
)
from app.shared.enums import CitationValidationStatus


# --------------------------------------------------------------------- fakes
class _AuditFake:
    rows = []

    @staticmethod
    async def record_start(**kwargs):
        row = {"id": uuid.uuid4(), **kwargs, "status": "started"}
        _AuditFake.rows.append(row)
        return row["id"]

    @staticmethod
    async def settle(call_id, **kwargs):
        return True


@pytest.fixture(autouse=True)
def _fake_audit(monkeypatch):
    _AuditFake.rows = []
    monkeypatch.setattr("app.services.agent.tools.registry.ToolCallAuditService", _AuditFake)


class _FakePrepared:
    provider = "fake"
    model = "fake-model"


DIRECTIVE = (
    "Đã dùng 13 ngày nghỉ ốm hưởng nguyên lương trong năm (tổng tối đa 20 ngày), "
    "nay ốm thêm 9 ngày: bao nhiêu ngày nguyên lương / 70% / không lương?"
)

GROUP = "the additional 9 sick days within the 20-day annual full-pay cap"
ALLOCATION_FACETS = [
    "trong 9 ngày ốm thêm, bao nhiêu ngày nghỉ ốm hưởng nguyên lương",
    "trong 9 ngày ốm thêm, bao nhiêu ngày nghỉ ốm hưởng 70%",
    "trong 9 ngày ốm thêm, bao nhiêu ngày nghỉ ốm không lương",
]
BUGGY_DRAFT = "7 ngày hưởng nguyên lương và 9 ngày hưởng 70% [1]."
CORRECT_DRAFT = "7 ngày hưởng nguyên lương, 2 ngày hưởng 70%, 0 ngày không lương [1]."


class _FakeGateway:
    """Plan returns grouped facets; compose behaviour is scriptable."""

    def __init__(self, *, plan_payload, compose_script=None):
        self.plan_payload = plan_payload
        self.compose_script = list(compose_script or [])
        self.compose_facets: list[str] = []
        self.compose_calls = 0

    async def complete(self, prepared, messages, **kwargs):
        system = str(getattr(messages[0], "content", ""))
        if "Split the user's question" in system:
            return SimpleNamespace(content=json.dumps(self.plan_payload, ensure_ascii=False))
        return SimpleNamespace(content='{"supported": true, "reason": "ok"}')

    async def stream(self, prepared, messages):
        human = str(getattr(messages[1], "content", ""))
        self.compose_calls += 1
        facet_line = next((ln for ln in human.splitlines() if ln.startswith("Facet to answer:")), "")
        facet = facet_line.split(":", 1)[-1].strip()
        self.compose_facets.append(facet)
        if self.compose_script:
            text = self.compose_script.pop(0)
        else:
            markers = re.findall(r"\[(\d+)\]", human)
            text = f"{facet} answered [{markers[0] if markers else '1'}]."
        yield SimpleNamespace(delta_text=text, delta_reasoning="", tool_calls=())


_FAKE_CONTENTS: dict[str, str] = {}


class _FakeCitationService:
    def prepare_evidence(self, raw_hits, *, project_id=None):
        records = []
        for idx, hit in enumerate(raw_hits, 1):
            meta = hit.get("metadata") or {}
            records.append(EvidenceRecord(
                evidence_id="cit-" + ("%024x" % idx),
                evidence_index=idx,
                document_id=uuid.UUID(meta["document_id"]),
                chunk_id=uuid.UUID(meta["chunk_id"]),
                source_digest=meta["source_digest"],
                page_index=0, page_number=1, parser_signature="test-parser",
                preview_url="/preview",
            ))
        return records, []

    def validate_evidence_with_content(self, records, user_id=None, project_id=None):
        contents = {r.evidence_id: _FAKE_CONTENTS.get(str(r.chunk_id), "content") for r in records}
        return {r.evidence_id: CitationValidationStatus.SUPPORTED for r in records}, contents


def _evidence_hit(content, chunk_marker):
    chunk_id = uuid.uuid4()
    _FAKE_CONTENTS[str(chunk_id)] = content
    return {
        "id": str(chunk_id), "title": "policy.pdf", "content": content, "score": 0.9,
        "metadata": {
            "document_id": str(uuid.uuid4()), "chunk_id": str(chunk_id),
            "source_digest": chunk_marker * 64, "page_index": 0, "page_number": 1,
            "parser_signature": "test-parser", "crop": None,
            "project_id": "ignored-by-fake",
        },
    }


def _ctx(**kw):
    base = dict(
        user_id=uuid.uuid4(), project_id=uuid.uuid4(),
        run_id=uuid.uuid4(), task_id=uuid.uuid4(), turn_number=1,
    )
    base.update(kw)
    return ToolContext(**base)


async def _run_pipeline(monkeypatch, gateway, hits, directive=DIRECTIVE):
    monkeypatch.setattr(
        "app.services.agent.tools.facet_pipeline.create_citation_evidence_service",
        lambda: _FakeCitationService(),
    )
    registry = build_default_registry()
    pipeline = FacetPipeline(registry)
    orig_context = pipeline._context

    def _ctx_with_fake(st, config, *, tracker, evidence_registry):
        c = orig_context(st, config, tracker=tracker, evidence_registry=evidence_registry)
        c.prepared_call_factory = lambda caller: (gateway, _FakePrepared())
        return c

    pipeline._context = _ctx_with_fake  # type: ignore[method-assign]
    run_id = uuid.uuid4()
    state = {
        "task_id": str(run_id), "run_id": str(run_id),
        "directive": directive,
        "user_id": str(uuid.uuid4()), "project_id": str(uuid.uuid4()),
        "selected_evidence": hits,
        "selected_evidence_run_id": str(run_id),
        "selected_evidence_turn": 1, "current_turn": 1,
        "evidence_reuse_approved": False, "history_evidence": [],
        "state_dir": "", "evidence_dir": "",
    }
    return await pipeline.run(state, config={"configurable": {}})


def _grouped_payload():
    return {"facets": [{"text": t, "group_id": GROUP} for t in ALLOCATION_FACETS]}


# ------------------------------------------------------------- group_facets
def test_group_facets_merges_same_group_with_semicolon():
    merged = group_facets(ALLOCATION_FACETS, [GROUP, GROUP, GROUP])
    assert len(merged) == 1
    assert merged[0] == "; ".join(ALLOCATION_FACETS)


def test_group_facets_ungrouped_and_singleton_groups_unchanged():
    assert group_facets(["a", "b"], ["", ""]) == ["a", "b"]
    assert group_facets(["a", "b"], None) == ["a", "b"]
    assert group_facets(["a", "b"], ["only-a", ""]) == ["a", "b"]
    # Position of the merged facet is its first member's slot.
    assert group_facets(["x", "a", "b", "y"], ["", "g", "g", ""]) == ["x", "a; b", "y"]
    # Group labels match case/whitespace-insensitively.
    assert group_facets(["a", "b"], ["G-Day", " g-day "]) == ["a; b"]


# ---------------------------------------------------------- numeric checker
def test_extract_total_days_prefers_additional_days_over_cap():
    assert extract_total_days(DIRECTIVE) == 9
    assert extract_total_days("How many of the additional 9 days are paid at 70%?") == 9
    assert extract_total_days("tổng tối đa 20 ngày") is None
    assert extract_total_days("bao nhiêu ngày hưởng 70%?") is None


def test_checker_catches_buggy_split_against_stated_total():
    violations = check_numeric_consistency(BUGGY_DRAFT, directive=DIRECTIVE)
    assert len(violations) == 1
    assert violations[0].total == 9
    assert violations[0].parts == {"full_pay": 7, "pct70": 9}
    assert violations[0].parts_sum == 16


def test_checker_catches_buggy_split_across_assembled_segments():
    assembled = "7 ngày hưởng nguyên lương [1].\n\n9 ngày hưởng 70% [1].\n\nKhông có ngày không lương nào [1]."
    violations = check_numeric_consistency(assembled, total=9)
    assert len(violations) == 1 and violations[0].parts_sum == 16


def test_checker_accepts_correct_split():
    assert check_numeric_consistency(CORRECT_DRAFT, directive=DIRECTIVE) == []
    assert extract_allocations(CORRECT_DRAFT) == {"full_pay": 7, "pct70": 2, "unpaid": 0}


def test_checker_ignores_cap_restatement_and_single_category():
    text = (
        "Tối đa 20 ngày hưởng nguyên lương trong năm. Đã dùng 13 ngày. "
        "Trong 9 ngày ốm thêm: 7 ngày hưởng nguyên lương, 2 ngày hưởng 70%, 0 ngày không lương [1]."
    )
    assert check_numeric_consistency(text, directive=DIRECTIVE) == []
    # A lone remainder statement is not an allocation listing.
    assert check_numeric_consistency("Còn lại 7 ngày hưởng nguyên lương [1].", total=9) == []
    # No stated total -> stay silent rather than guess.
    assert check_numeric_consistency(BUGGY_DRAFT, directive="bao nhiêu ngày hưởng 70%?") == []


# ------------------------------------------------------------- facet.plan
@pytest.mark.anyio
async def test_facet_plan_handler_returns_groups_and_keeps_legacy_strings():
    registry = build_default_registry()
    gateway = _FakeGateway(plan_payload=_grouped_payload())
    ctx = _ctx(prepared_call_factory=lambda caller: (gateway, _FakePrepared()))
    result = await registry.execute("facet.plan", ctx, {"directive": DIRECTIVE})
    assert result.metadata["fallback"] is False
    assert result.metadata["facets"] == ALLOCATION_FACETS
    assert result.metadata["facet_groups"] == [GROUP] * 3

    legacy = _FakeGateway(plan_payload={"facets": ["alpha beta", "gamma delta"]})
    ctx2 = _ctx(prepared_call_factory=lambda caller: (legacy, _FakePrepared()))
    result2 = await registry.execute("facet.plan", ctx2, {"directive": "alpha beta and gamma delta?"})
    assert result2.metadata["facets"] == ["alpha beta", "gamma delta"]
    assert result2.metadata["facet_groups"] == ["", ""]


# ---------------------------------------------------------------- pipeline
@pytest.mark.anyio
async def test_pipeline_grouped_facets_compose_once(monkeypatch):
    hit = _evidence_hit("nghỉ ốm hưởng nguyên lương 70% không lương phép năm", "a")
    gateway = _FakeGateway(plan_payload=_grouped_payload())
    update = await _run_pipeline(monkeypatch, gateway, [hit])
    assert gateway.compose_calls == 1
    composed_facet = gateway.compose_facets[0]
    for text in ALLOCATION_FACETS:
        assert text in composed_facet
    assert update["facets"] == ["; ".join(ALLOCATION_FACETS)]
    assert "answered [1]" in update["final_answer"]
    # The loop builds public citations by matching validated records
    # against state selected_evidence; the pipeline must publish its hits
    # (native tool-calling no longer populates them via the sandbox path).
    assert update["selected_evidence"] and update["selected_evidence"][0]["id"] == hit["id"]
    assert update["selected_evidence_run_id"]
    assert update["evidence_reuse_approved"] is True


@pytest.mark.anyio
async def test_pipeline_ungrouped_facets_keep_legacy_behaviour(monkeypatch):
    hit1 = _evidence_hit("alpha beta seven days", "a")
    hit2 = _evidence_hit("gamma delta penalty fine", "c")
    gateway = _FakeGateway(plan_payload={"facets": ["alpha beta", "gamma delta"]})
    update = await _run_pipeline(
        monkeypatch, gateway, [hit1, hit2],
        directive="alpha beta and gamma delta?",
    )
    assert gateway.compose_calls == 2
    assert gateway.compose_facets == ["alpha beta", "gamma delta"]
    assert "alpha beta answered [1]" in update["final_answer"]
    assert "gamma delta answered [2]" in update["final_answer"]


@pytest.mark.anyio
async def test_pipeline_numeric_repair_recomposes_once(monkeypatch):
    hit = _evidence_hit("nghỉ ốm hưởng nguyên lương 70% không lương phép năm", "a")
    gateway = _FakeGateway(
        plan_payload=_grouped_payload(),
        compose_script=[BUGGY_DRAFT, CORRECT_DRAFT],
    )
    update = await _run_pipeline(monkeypatch, gateway, [hit])
    # Initial compose + exactly one numeric repair recompose.
    assert gateway.compose_calls == 2
    assert CORRECT_DRAFT in update["final_answer"]
    assert not update.get("numeric_consistency_warnings")


@pytest.mark.anyio
async def test_pipeline_numeric_still_violating_keeps_text_with_warning(monkeypatch):
    hit = _evidence_hit("nghỉ ốm hưởng nguyên lương 70% không lương phép năm", "a")
    gateway = _FakeGateway(
        plan_payload=_grouped_payload(),
        compose_script=[BUGGY_DRAFT, BUGGY_DRAFT],
    )
    update = await _run_pipeline(monkeypatch, gateway, [hit])
    assert gateway.compose_calls == 2
    # Never silently rewritten: the violating text survives verbatim...
    assert BUGGY_DRAFT in update["final_answer"]
    # ...but the violation is recorded internally, not hidden.
    warnings = update.get("numeric_consistency_warnings") or []
    assert len(warnings) == 1
    assert warnings[0]["total"] == 9
    assert warnings[0]["parts_sum"] == 16
    assert warnings[0]["parts"] == {"full_pay": 7, "pct70": 9}
