"""Seniority-band consistency + assembled-text numeric checks.

Live failure guarded here (q1, observed 2026-12-15): the answer stated
"thâm niên 7 năm" but applied the band "từ đủ 3 năm đến dưới 5 năm" and
concluded 16 days of annual leave (correct band for 7 years is 5 to
under 10 years -> 18 days). Neither the verifier nor the old numeric
checker caught it, because the old checker only verified that
pay-category day counts sum to a stated total within one draft facet.

The band check fires only when three elements are all explicit in the
checked text: a band clause, a derived seniority value ("N năm" tied to
"thâm niên", or the difference of two "năm YYYY" marks), and an assigned
"N ngày" in the band's sentence. Word numbers, an unstated band, a
missing derived value, and table enumerations are deliberately silent.
"""
from __future__ import annotations

import json
import uuid
from types import SimpleNamespace

import pytest

from app.schemas.dto.source import EvidenceRecord
from app.services.agent.tools.catalog import build_default_registry
from app.services.agent.tools.contract import ToolResult
from app.services.agent.tools.facet_pipeline import FacetPipeline
from app.services.agent.tools.numeric_consistency import (
    BandViolation,
    build_expected_money,
    build_expected_split,
    check_allocation_vs_expected,
    check_money_vs_expected,
    check_band_consistency,
    check_numeric_consistency,
    extract_derived_years,
)
from app.shared.enums import CitationValidationStatus


WRONG_BAND_DRAFT = (
    "Thâm niên 7 năm thuộc khoảng từ đủ 3 năm đến dưới 5 năm "
    "nên được nghỉ 16 ngày phép năm [1]."
)
CORRECT_BAND_DRAFT = (
    "Thâm niên 7 năm thuộc khoảng từ đủ 5 năm đến dưới 10 năm "
    "nên được nghỉ 18 ngày phép năm [1]."
)

# Regression fixtures (same shapes as tests/test_facet_grouping.py).
DIRECTIVE = (
    "Đã dùng 13 ngày nghỉ ốm hưởng nguyên lương trong năm (tổng tối đa 20 ngày), "
    "nay ốm thêm 9 ngày: bao nhiêu ngày nguyên lương / 70% / không lương?"
)
BUGGY_DRAFT = "7 ngày hưởng nguyên lương và 9 ngày hưởng 70% [1]."
CORRECT_DRAFT = "7 ngày hưởng nguyên lương, 2 ngày hưởng 70%, 0 ngày không lương [1]."


# --------------------------------------------------------------- band unit
def test_wrong_band_q1_draft_is_caught_with_clear_message():
    violations = check_band_consistency(WRONG_BAND_DRAFT)
    assert len(violations) == 1
    violation = violations[0]
    assert isinstance(violation, BandViolation)
    assert (violation.band_low, violation.band_high) == (3, 5)
    assert violation.derived_years == 7
    assert violation.assigned_days == 16
    assert "7 years" in violation.message
    assert "[3, 5)" in violation.message
    assert "16 days" in violation.message
    # The unified entry point surfaces the same violation on request.
    unified = check_numeric_consistency(WRONG_BAND_DRAFT, include_bands=True)
    assert len(unified) == 1 and isinstance(unified[0], BandViolation)


def test_correct_band_draft_is_not_flagged():
    assert check_band_consistency(CORRECT_BAND_DRAFT) == []


@pytest.mark.parametrize(
    ("draft", "flagged"),
    [
        # Lower bound is inclusive: 5 years belongs to [5, 10).
        ("Thâm niên 5 năm thuộc khoảng từ đủ 5 năm đến dưới 10 năm nên được 18 ngày [1].", False),
        # Upper bound is exclusive: 10 years is outside [5, 10).
        ("Thâm niên 10 năm thuộc khoảng từ đủ 5 năm đến dưới 10 năm nên được 18 ngày [1].", True),
        # Shared-unit form: "từ đủ 3 đến dưới 5 năm".
        ("Thâm niên 7 năm thuộc khoảng từ đủ 3 đến dưới 5 năm nên được 16 ngày [1].", True),
        # Hyphen form: "từ 3 - 5 năm".
        ("Thâm niên 7 năm thuộc khoảng từ 3 - 5 năm nên được 16 ngày [1].", True),
        # Derived value in an earlier sentence, still explicit in the draft.
        (
            "Nhân viên có thâm niên 7 năm. Khoảng từ đủ 3 đến dưới 5 năm "
            "được nghỉ 16 ngày phép năm [1].",
            True,
        ),
        # Derived value from two explicit year marks (2025 - 2018 = 7).
        (
            "Tính từ năm 2018 đến năm 2025, thuộc khoảng từ đủ 3 năm đến dưới 5 năm "
            "nên được 16 ngày [1].",
            True,
        ),
    ],
)
def test_band_boundary_and_clause_forms(draft, flagged):
    assert bool(check_band_consistency(draft)) is flagged, draft


def test_band_table_enumeration_is_not_flagged():
    # A table listing every band is not an application of the wrong band:
    # one stated band contains the derived value, and the derived mention
    # is outside the other bands' sentence.
    text = (
        "Bảng số ngày phép năm: từ đủ 3 năm đến dưới 5 năm: 16 ngày; "
        "từ đủ 5 năm đến dưới 10 năm: 18 ngày. Nhân viên có thâm niên 7 năm [1]."
    )
    assert extract_derived_years(text) == 7
    assert check_band_consistency(text) == []


@pytest.mark.parametrize(
    "text",
    [
        # No derived value stated: band + assigned days only.
        "Khoảng từ đủ 3 năm đến dưới 5 năm được nghỉ 16 ngày phép năm [1].",
        # No band stated at all.
        "Thâm niên 7 năm được nghỉ 16 ngày phép năm [1].",
        # Band stated but no assigned day count in its sentence.
        "Thâm niên 7 năm thuộc khoảng từ đủ 3 năm đến dưới 5 năm [1].",
        # Assigned days in a different sentence from the band.
        (
            "Thâm niên 7 năm thuộc khoảng từ đủ 3 năm đến dưới 5 năm [1]. "
            "Được nghỉ 16 ngày phép năm."
        ),
        # Word numbers everywhere: no digits, so nothing is extracted.
        "Thâm niên bảy năm thuộc khoảng từ đủ ba năm đến dưới năm năm, được mười sáu ngày [1].",
        # "kinh nghiệm" wording without "thâm niên" and without a year pair.
        "Có 7 năm kinh nghiệm, thuộc khoảng từ đủ 3 năm đến dưới 5 năm nên được 16 ngày [1].",
    ],
)
def test_band_check_stays_silent_when_an_element_is_missing(text):
    assert check_band_consistency(text) == [], text


# --------------------------------------------------- allocation regression
def test_allocation_total_regression_7_plus_9_caught():
    violations = check_numeric_consistency(BUGGY_DRAFT, directive=DIRECTIVE)
    assert len(violations) == 1
    assert violations[0].total == 9
    assert violations[0].parts == {"full_pay": 7, "pct70": 9}
    assert violations[0].parts_sum == 16


def test_allocation_total_regression_7_plus_2_plus_0_accepted():
    assert check_numeric_consistency(CORRECT_DRAFT, directive=DIRECTIVE) == []
    assert check_numeric_consistency(CORRECT_DRAFT, directive=DIRECTIVE, include_bands=True) == []


# ------------------------------------------------------------ pipeline fakes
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


class _FakeGateway:
    """Plan returns a fixed payload; compose is scripted per facet/repair."""

    def __init__(self, *, plan_payload, compose_handler):
        self.plan_payload = plan_payload
        self.compose_handler = compose_handler
        self.compose_facets: list[str] = []
        self.compose_repairing: list[bool] = []
        self.compose_calls = 0

    async def complete(self, prepared, messages, **kwargs):
        system = str(getattr(messages[0], "content", ""))
        if "Split the user's question" in system:
            return SimpleNamespace(content=json.dumps(self.plan_payload, ensure_ascii=False))
        return SimpleNamespace(content='{"supported": true, "reason": "ok"}')

    async def stream(self, prepared, messages):
        system = str(getattr(messages[0], "content", ""))
        human = str(getattr(messages[1], "content", ""))
        self.compose_calls += 1
        repairing = "Previous attempt failed verification" in system
        self.compose_repairing.append(repairing)
        facet_line = next((ln for ln in human.splitlines() if ln.startswith("Facet to answer:")), "")
        facet = facet_line.split(":", 1)[-1].strip()
        self.compose_facets.append(facet)
        yield SimpleNamespace(
            delta_text=self.compose_handler(facet=facet, repairing=repairing),
            delta_reasoning="",
            tool_calls=(),
        )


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


async def _run_pipeline(monkeypatch, gateway, hits, directive):
    monkeypatch.setattr(
        "app.services.agent.tools.facet_pipeline.create_citation_evidence_service",
        lambda: _FakeCitationService(),
    )
    registry = build_default_registry()
    pipeline = FacetPipeline(registry)
    orig_context = pipeline._context

    def _ctx_with_fake(st, config, *, tracker, evidence_registry):
        ctx = orig_context(st, config, tracker=tracker, evidence_registry=evidence_registry)
        ctx.prepared_call_factory = lambda caller: (gateway, _FakePrepared())
        return ctx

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


ALLOCATION_FACETS = [
    "trong 9 ngày ốm thêm, bao nhiêu ngày nghỉ ốm hưởng nguyên lương",
    "trong 9 ngày ốm thêm, bao nhiêu ngày nghỉ ốm hưởng 70%",
]


# ------------------------------------------------- assembled-text pipeline
@pytest.mark.anyio
async def test_assembled_total_contradiction_repairs_correct_facet(monkeypatch):
    # Each segment alone passes the per-draft check (one category each);
    # only the assembled text contradicts the stated total of 9 days.
    assert check_numeric_consistency("7 ngày hưởng nguyên lương [1].", total=9) == []
    assert check_numeric_consistency("9 ngày hưởng 70% [1].", total=9) == []

    hit = _evidence_hit("nghỉ ốm hưởng nguyên lương 70% không lương phép năm ốm thêm ngày", "a")

    def handler(*, facet, repairing):
        if "70%" in facet:
            return "2 ngày hưởng 70% [1]." if repairing else "9 ngày hưởng 70% [1]."
        return "7 ngày hưởng nguyên lương [1]."

    gateway = _FakeGateway(
        plan_payload={"facets": ALLOCATION_FACETS},
        compose_handler=handler,
    )
    update = await _run_pipeline(monkeypatch, gateway, [hit], directive=DIRECTIVE)

    # Two initial composes + exactly one assembled-text repair, aimed at
    # the 70% facet (the last segment contributing an allocation count).
    assert gateway.compose_calls == 3
    assert gateway.compose_repairing == [False, False, True]
    assert gateway.compose_facets[2] == ALLOCATION_FACETS[1]
    assert "7 ngày hưởng nguyên lương [1]." in update["final_answer"]
    assert "2 ngày hưởng 70% [1]." in update["final_answer"]
    assert "9 ngày hưởng 70%" not in update["final_answer"]
    assert not update.get("numeric_consistency_warnings")


@pytest.mark.anyio
async def test_assembled_band_violation_repairs_facet_once(monkeypatch):
    hit = _evidence_hit("thâm niên năm ngày nghỉ phép năm bảng khoảng thâm niên", "b")

    def handler(*, facet, repairing):
        return CORRECT_BAND_DRAFT if repairing else WRONG_BAND_DRAFT

    gateway = _FakeGateway(
        plan_payload={"facets": ["thâm niên và số ngày nghỉ phép năm"]},
        compose_handler=handler,
    )
    update = await _run_pipeline(
        monkeypatch, gateway, [hit],
        directive="Nhân viên thâm niên bao nhiêu năm thì được nghỉ mấy ngày phép năm?",
    )
    assert gateway.compose_calls == 2
    assert gateway.compose_repairing == [False, True]
    assert CORRECT_BAND_DRAFT in update["final_answer"]
    assert "16 ngày" not in update["final_answer"]
    assert not update.get("numeric_consistency_warnings")


@pytest.mark.anyio
async def test_assembled_band_still_violating_keeps_text_with_warning(monkeypatch):
    hit = _evidence_hit("thâm niên năm ngày nghỉ phép năm bảng khoảng thâm niên", "c")

    def handler(*, facet, repairing):
        return WRONG_BAND_DRAFT

    gateway = _FakeGateway(
        plan_payload={"facets": ["thâm niên và số ngày nghỉ phép năm"]},
        compose_handler=handler,
    )
    update = await _run_pipeline(
        monkeypatch, gateway, [hit],
        directive="Nhân viên thâm niên bao nhiêu năm thì được nghỉ mấy ngày phép năm?",
    )
    assert gateway.compose_calls == 2
    # Never silently rewritten: the violating text survives verbatim...
    assert WRONG_BAND_DRAFT in update["final_answer"]
    # ...but the violation is recorded internally.
    warnings = update.get("numeric_consistency_warnings") or []
    assert len(warnings) == 1
    assert warnings[0]["kind"] == "seniority_band"
    assert warnings[0]["scope"] == "assembled"
    assert warnings[0]["facet_index"] == 0
    assert warnings[0]["band_low"] == 3
    assert warnings[0]["band_high"] == 5
    assert warnings[0]["derived_years"] == 7
    assert warnings[0]["assigned_days"] == 16


# --------------------------------------- premise-based expected split checks
# Live failure (2026-12-15): draft assigned ALL 8 additional days to full
# pay ("8 ngày nguyên lương; không có ngày nào hưởng 70%") although 15 days
# were already used against the 20-day cap. Only one category carried a
# number, so the total check stayed silent and the verifier passed the cap
# excerpt as support.
CAPS_EVIDENCE = (
    "Người lao động nghỉ ốm có xác nhận của cơ sở y tế được hưởng nguyên lương "
    "tối đa 20 ngày trong một năm dương lịch. Phần thời gian nghỉ ốm vượt quá "
    "20 ngày nhưng không quá 30 ngày trong năm được hưởng 70% lương. Phần thời "
    "gian nghỉ ốm vượt quá 30 ngày trong năm không được hưởng lương."
)
ALLOCATION_FACET = (
    "trong 9 ngày ốm thêm, bao nhiêu ngày hưởng nguyên lương, "
    "bao nhiêu ngày hưởng 70%, bao nhiêu ngày không lương"
)
ALL_FULL_PAY_DRAFT = (
    "9 ngày hưởng nguyên lương. Không có ngày nào hưởng 70% lương "
    "và không có ngày nào không hưởng lương [1]."
)


def test_expected_split_from_directive_premises_and_caps():
    expected = build_expected_split(DIRECTIVE, ALLOCATION_FACET, [CAPS_EVIDENCE])
    assert expected is not None
    assert expected.prior_used == 13
    assert expected.additional_days == 9
    assert expected.full_cap == 20
    assert expected.second_cap == 30
    assert expected.parts == {"full_pay": 7, "pct70": 2, "unpaid": 0}


def test_allocation_vs_expected_catches_all_full_pay():
    expected = build_expected_split(DIRECTIVE, ALLOCATION_FACET, [CAPS_EVIDENCE])
    violations = check_allocation_vs_expected(ALL_FULL_PAY_DRAFT, expected)
    assert len(violations) == 1
    assert violations[0].draft_parts == {"full_pay": 9, "pct70": 0, "unpaid": 0}
    assert violations[0].expected_parts == {"full_pay": 7, "pct70": 2, "unpaid": 0}
    assert "full_pay=7" in violations[0].message


def test_allocation_vs_expected_accepts_correct_and_remainder():
    expected = build_expected_split(DIRECTIVE, ALLOCATION_FACET, [CAPS_EVIDENCE])
    assert check_allocation_vs_expected(CORRECT_DRAFT, expected) == []
    # A lone remainder statement that matches the expected category passes.
    assert check_allocation_vs_expected(
        "Còn lại 7 ngày hưởng nguyên lương [1].", expected
    ) == []


def test_expected_split_silent_without_premises_or_caps():
    assert build_expected_split(
        "Bao nhiêu ngày hưởng nguyên lương?", ALLOCATION_FACET, [CAPS_EVIDENCE]
    ) is None
    assert build_expected_split(DIRECTIVE, ALLOCATION_FACET, ["không có thông tin trần"]) is None


@pytest.mark.anyio
async def test_pipeline_premise_violation_repairs_once(monkeypatch):
    hit = _evidence_hit(CAPS_EVIDENCE + " nghỉ ốm hưởng nguyên lương 70% không lương", "d")

    def handler(*, facet, repairing):
        return CORRECT_DRAFT if repairing else ALL_FULL_PAY_DRAFT

    gateway = _FakeGateway(
        plan_payload={"facets": [ALLOCATION_FACET]},
        compose_handler=handler,
    )
    update = await _run_pipeline(monkeypatch, gateway, [hit], directive=DIRECTIVE)
    assert gateway.compose_calls == 2
    assert gateway.compose_repairing == [False, True]
    assert CORRECT_DRAFT in update["final_answer"]
    assert not update.get("numeric_consistency_warnings")


@pytest.mark.anyio
async def test_weak_coverage_facet_triggers_supplement_fanout(monkeypatch):
    # Facet 2 has supporting records, but their term overlap with the facet
    # is weak (0.3-0.5 band): coverage counts as weak and must trigger one
    # supplement fanout even though records are non-empty. Facet 1 is
    # strongly covered and must not fan out.
    hit1 = _evidence_hit("phụ cấp ăn trưa tính thế nào theo quy chế", "a")
    hit2 = _evidence_hit("phụ cấp đi lại theo quy chế", "b")

    def handler(*, facet, repairing):
        return "Trả lời dựa trên bằng chứng [1]."

    gateway = _FakeGateway(
        plan_payload={
            "facets": [
                "phụ cấp ăn trưa tính thế nào theo quy chế",
                "điều kiện hưởng phụ cấp đi lại theo quy chế lương năm 2026 đối với nhân viên",
            ]
        },
        compose_handler=handler,
    )

    from app.services.agent.tools.registry import AgentToolRegistry

    fanout_facets: list[str] = []
    original_execute = AgentToolRegistry.execute

    async def counting_execute(self, name, ctx, args=None, **kwargs):
        if name == "retrieval.fanout":
            variants = (args or {}).get("variants") or []
            fanout_facets.extend(str(v) for v in variants)
            return ToolResult(content="", sources=[])
        return await original_execute(self, name, ctx, args, **kwargs)

    monkeypatch.setattr(AgentToolRegistry, "execute", counting_execute)
    update = await _run_pipeline(
        monkeypatch, gateway, [hit1, hit2],
        directive="Phụ cấp ăn trưa tính thế nào và điều kiện hưởng phụ cấp đi lại theo quy chế lương năm 2026 đối với nhân viên?",
    )
    assert len(fanout_facets) == 1
    assert "điều kiện hưởng phụ cấp đi lại" in fanout_facets[0]
    assert "phụ cấp ăn trưa" not in fanout_facets[0]
    assert update["final_answer"]


@pytest.mark.anyio
async def test_multi_document_facet_gets_evidence_from_both_documents(monkeypatch):
    hit_a = _evidence_hit(
        "định nghĩa ngày làm việc là các ngày từ thứ hai đến thứ sáu trừ lễ", "e"
    )
    hit_b = _evidence_hit("phụ cấp ăn trưa ngày công thực tế đi làm", "f")

    def handler(*, facet, repairing):
        return "Trả lời dựa trên bằng chứng [1]."

    gateway = _FakeGateway(
        plan_payload={
            "facets": [
                "phụ cấp ăn trưa tính thế nào",
                "nêu cả hai định nghĩa ngày làm việc trong hai tài liệu",
            ]
        },
        compose_handler=handler,
    )
    update = await _run_pipeline(
        monkeypatch, gateway, [hit_a, hit_b],
        directive="Hai tài liệu định nghĩa ngày làm việc khác nhau và phụ cấp ăn trưa tính thế nào?",
    )
    facets_state = update["facet_tracker_state"]["facets"]
    both_docs_indexes = facets_state[1]["evidence_indexes"]
    # The multi-document facet must see records from both documents
    # (hit_a is evidence_index 1, hit_b is 2 in pipeline order).
    assert 1 in both_docs_indexes and 2 in both_docs_indexes


# ------------------------------------------------- money-premise checks (QL1)
# Live failure (salary/KPI test): grouped facet answered with the
# pre-uplift grade base as if it already included the 10% seniority
# uplift (20tr -> bonus 30tr -> total 50tr; correct is 22/33/55).
SALARY_DIRECTIVE = (
    "Một nhân viên thuộc ngạch B, thâm niên công tác 6 năm, xếp loại KPI "
    "tháng này là loại A. Hãy tính: (1) lương cơ bản tháng này? "
    "(2) tiền thưởng KPI tháng này? (3) tổng thu nhập tháng này?"
)
SALARY_EVIDENCE = (
    "Ngạch B (chuyên viên): 20.000.000 đồng/tháng. Nhân viên có thâm niên "
    "từ đủ 5 năm trở lên được cộng hệ số thâm niên 10% vào lương cơ bản. "
    "Loại A: thưởng 150% lương cơ bản của tháng."
)
WRONG_MONEY_DRAFT = (
    "(1) Lương cơ bản tháng này của nhân viên là 20.000.000 đồng, đã gồm "
    "hệ số thâm niên 10% ([1]). (2) Tiền thưởng KPI tháng này là 150% lương "
    "cơ bản, tức là 150% x 20.000.000 = 30.000.000 đồng ([1]). "
    "(3) Tổng thu nhập tháng này là 20.000.000 + 30.000.000 = 50.000.000 đồng ([1])."
)
CORRECT_MONEY_DRAFT = (
    "(1) Lương cơ bản là 22.000.000 đồng (20.000.000 + 10% hệ số thâm niên) [1]. "
    "(2) Tiền thưởng KPI là 33.000.000 đồng (150% x 22.000.000) [1]. "
    "(3) Tổng thu nhập là 55.000.000 đồng [1]."
)


def test_expected_money_from_premises():
    expected = build_expected_money(SALARY_DIRECTIVE, [SALARY_EVIDENCE])
    assert expected is not None
    assert expected.grade_base == 20_000_000
    assert expected.base_amount == 22_000_000
    assert expected.bonus_amount == 33_000_000
    assert expected.total_amount == 55_000_000


def test_money_vs_expected_catches_wrong_base():
    expected = build_expected_money(SALARY_DIRECTIVE, [SALARY_EVIDENCE])
    violations = check_money_vs_expected(WRONG_MONEY_DRAFT, expected)
    assert len(violations) == 1
    assert violations[0].expected_base == 22_000_000
    assert violations[0].expected_bonus == 33_000_000
    assert violations[0].draft_claims["base"] == 20_000_000


def test_money_vs_expected_accepts_correct_and_silent_without_premises():
    expected = build_expected_money(SALARY_DIRECTIVE, [SALARY_EVIDENCE])
    assert check_money_vs_expected(CORRECT_MONEY_DRAFT, expected) == []
    assert build_expected_money("Nhân viên lương bao nhiêu?", [SALARY_EVIDENCE]) is None


@pytest.mark.anyio
async def test_pipeline_money_violation_repairs_once(monkeypatch):
    hit = _evidence_hit(SALARY_EVIDENCE + " lương cơ bản ngạch B thâm niên thưởng KPI", "a")

    def handler(*, facet, repairing):
        return CORRECT_MONEY_DRAFT if repairing else WRONG_MONEY_DRAFT

    gateway = _FakeGateway(
        plan_payload={"facets": ["lương cơ bản, tiền thưởng KPI và tổng thu nhập của nhân viên ngạch B thâm niên 6 năm xếp loại A"]},
        compose_handler=handler,
    )
    update = await _run_pipeline(monkeypatch, gateway, [hit], directive=SALARY_DIRECTIVE)
    assert gateway.compose_calls == 2
    assert gateway.compose_repairing == [False, True]
    assert CORRECT_MONEY_DRAFT in update["final_answer"]
    assert not update.get("numeric_consistency_warnings")


# ------------------------------------------- ordinal-word band paraphrases
# Live failure (2026-12-15, second occurrence): the model stated 7 years of
# seniority but paraphrased the 1-to-under-3-years band in ordinal words
# ("từ năm thứ nhất đến trước năm thứ ba") and concluded 14 days.
ORDINAL_WRONG_DRAFT = (
    "Thâm niên công tác của bạn tính đến năm 2026 là 7 năm. "
    "Bạn được hưởng 14 ngày phép năm tính từ năm thứ nhất đến trước năm thứ ba [1]."
)
ORDINAL_CORRECT_DRAFT = (
    "Thâm niên công tác là 7 năm. "
    "Bạn được hưởng 18 ngày phép năm, tính từ năm thứ năm đến trước năm thứ mười [1]."
)


def test_band_ordinal_word_paraphrase_is_flagged():
    violations = check_band_consistency(ORDINAL_WRONG_DRAFT)
    assert len(violations) == 1
    assert violations[0].band_low == 1
    assert violations[0].band_high == 3
    assert violations[0].derived_years == 7
    assert violations[0].assigned_days == 14


def test_band_ordinal_correct_paraphrase_passes():
    assert check_band_consistency(ORDINAL_CORRECT_DRAFT) == []


def test_band_ordinal_digit_form_is_flagged():
    draft = (
        "Thâm niên là 7 năm. "
        "Được hưởng 14 ngày phép năm tính từ năm thứ 1 đến trước năm thứ 3 [1]."
    )
    violations = check_band_consistency(draft)
    assert len(violations) == 1
    assert (violations[0].band_low, violations[0].band_high) == (1, 3)
