"""Lát C: planner parallel recall + facet-seeding, deterministic split.

Guards: unlabelled directive -> recall and facet.plan share one batch;
labelled directive -> no facet.plan LLM call at all; facet flag off ->
legacy planner behaviour; facet.plan failure -> planner stays valid and
leaves the tracker empty so the pipeline re-plans as before.
"""
from __future__ import annotations

import json
import uuid
from types import SimpleNamespace

import pytest

from app.services.agent.facet_tracker import FacetTracker
from app.services.agent.steps import planner as planner_mod
from app.services.agent.tools.facet_pipeline import resolve_facet_tracker
from app.services.agent.tools.facet_split import facet_groups_for_split, split_facets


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
        for row in _AuditFake.rows:
            if row["id"] == call_id:
                row.update(kwargs)
        return True


@pytest.fixture(autouse=True)
def _fake_audit(monkeypatch):
    _AuditFake.rows = []
    monkeypatch.setattr("app.services.agent.tools.registry.ToolCallAuditService", _AuditFake)


class _FakePrepared:
    provider = "fake"
    model = "fake-model"


class _FakeGateway:
    """Counts facet.plan calls; can be scripted to fail planning."""

    def __init__(self, *, facets=None, plan_fails=False):
        self.facets = facets or [
            "thâm niên công tác tính đến năm 2026 là bao nhiêu năm",
            "số ngày nghỉ phép năm được hưởng",
        ]
        self.plan_fails = plan_fails
        self.plan_calls = 0

    async def complete(self, prepared, messages, **kwargs):
        system = str(getattr(messages[0], "content", ""))
        if "Split the user's question" in system:
            self.plan_calls += 1
            if self.plan_fails:
                raise RuntimeError("provider cannot structured-output")
            return SimpleNamespace(content=json.dumps({"facets": self.facets}, ensure_ascii=False))
        return SimpleNamespace(content='{"supported": true, "reason": "ok"}')

    async def stream(self, prepared, messages):  # pragma: no cover - planner never streams
        yield SimpleNamespace(delta_text="", delta_reasoning="", tool_calls=())


class _FakeMemory:
    @staticmethod
    async def recall_context(user_id=None, project_id=None, query=""):
        return SimpleNamespace(
            l1_recent=[], l2_project=["recalled-project-memory"],
            l3_global=[], explicit_preferences=None,
        )


def _planner_state(tmp_path, directive, gateway):
    return {
        "task_id": str(uuid.uuid4()),
        "directive": directive,
        "user_id": str(uuid.uuid4()),
        "project_id": str(uuid.uuid4()),
        "state_dir": str(tmp_path / "ws"),
        "domain_context": "",
        "constraints": [],
        "turns": [],
        "max_turns": 10,
        "state_files": [],
        "turn_summaries": [],
        # Host-injected gateway seam picked up by the planner ToolContext.
        "prepared_call_factory": lambda caller: (gateway, _FakePrepared()),
    }


def _setup_planner(monkeypatch, *, facet_enabled):
    monkeypatch.setattr(planner_mod, "MemoryService", _FakeMemory)
    monkeypatch.setattr(planner_mod.settings, "AGENT_TOOLS_ENABLED", True)
    monkeypatch.setattr(planner_mod.settings, "MEMORY_RECALL_ENABLED", True)
    monkeypatch.setattr(planner_mod.settings, "AGENT_FACET_PIPELINE_ENABLED", facet_enabled)


def _tool_rows():
    return [(r["tool_name"], r.get("batch_id")) for r in _AuditFake.rows]


# ------------------------------------------------------------- facet_split
def test_split_parenthesised_numbers_from_golden_set():
    directive = (
        "(1) Tính đến năm 2026, thâm niên công tác của tôi là bao nhiêu năm "
        "và tôi được hưởng bao nhiêu ngày nghỉ phép năm? "
        "(2) Nếu tôi nghỉ phép năm 4 ngày thì ai sẽ phê duyệt đợt nghỉ này?"
    )
    parts = split_facets(directive)
    assert len(parts) == 2
    assert parts[0].startswith("Tính đến năm 2026, thâm niên")
    assert parts[1].startswith("Nếu tôi nghỉ phép năm 4 ngày")


def test_split_parenthesised_letters_a_b_keeps_counts_intact():
    directive = (
        "Hai tài liệu định nghĩa cụm 'ngày làm việc' khác nhau. "
        "(a) Nêu cả hai định nghĩa đó, và cho biết khi áp dụng cho chấm công "
        "thì phải theo định nghĩa của văn bản nào, vì sao? "
        "(b) Nếu tôi phải nộp giấy chứng nhận trong thời hạn 3 ngày làm việc "
        "kể từ Thứ Sáu, thì hạn chót rơi vào ngày nào trong tuần?"
    )
    parts = split_facets(directive)
    assert len(parts) == 2
    assert parts[0].startswith("Nêu cả hai định nghĩa")
    assert "3 ngày làm việc" in parts[1]


def test_split_bare_numbered_at_clause_start():
    directive = "Hãy tính: 1. thâm niên là bao nhiêu năm? 2. ai phê duyệt đợt nghỉ?"
    assert split_facets(directive) == [
        "thâm niên là bao nhiêu năm?",
        "ai phê duyệt đợt nghỉ?",
    ]


def test_split_unlabelled_golden_question_returns_empty():
    directive = (
        "Tôi đã ký hợp đồng lao động chính thức từ ngày 01/01/2019. "
        "Tính đến năm 2026, thâm niên công tác của tôi là bao nhiêu năm "
        "và tôi được hưởng bao nhiêu ngày nghỉ phép năm? "
        "Nếu tôi nghỉ phép năm 4 ngày thì ai sẽ phê duyệt đợt nghỉ này?"
    )
    assert split_facets(directive) == []


def test_split_dates_and_counts_never_split():
    assert split_facets("Ký từ 01/03/2019, đến 2026 là mấy năm?") == []
    assert split_facets(
        "Hạn nộp trong thời hạn 3 ngày làm việc kể từ Thứ Sáu là ngày nào?"
    ) == []
    assert split_facets(
        "Điều 3.1 quy định 5 ngày. Điều 3.2 quy định tiếp theo như thế nào?"
    ) == []
    # A single label is not a split (needs >= 2 parts).
    assert split_facets("(1) câu hỏi duy nhất?") == []


# ------------------------------------------------------------------ planner
@pytest.mark.anyio
async def test_planner_batch_recall_and_facet_plan_share_batch_id(monkeypatch, tmp_path):
    gateway = _FakeGateway()
    _setup_planner(monkeypatch, facet_enabled=True)
    state = _planner_state(
        tmp_path,
        "Tính đến năm 2026, thâm niên là bao nhiêu năm và được hưởng bao nhiêu ngày phép năm?",
        gateway,
    )
    update = await planner_mod.planner_node(state)

    assert gateway.plan_calls == 1
    rows = _tool_rows()
    assert [name for name, _ in rows] == ["memory.recall_context", "facet.plan"]
    batch_ids = {bid for _, bid in rows}
    assert len(batch_ids) == 1 and None not in batch_ids
    assert update["facets"] == gateway.facets
    assert update["facet_groups"] == ["", ""]
    assert "recalled-project-memory" in update["messages"][1].content
    # The pipeline rebuilds the tracker from the seeded state.
    tracker = resolve_facet_tracker({**state, **update})
    assert isinstance(tracker, FacetTracker)
    assert tracker.facet_texts() == gateway.facets


@pytest.mark.anyio
async def test_planner_labelled_directive_skips_facet_plan_llm(monkeypatch, tmp_path):
    gateway = _FakeGateway()
    _setup_planner(monkeypatch, facet_enabled=True)
    state = _planner_state(
        tmp_path,
        "(1) Tính đến năm 2026, thâm niên là bao nhiêu năm? "
        "(2) Nếu tôi nghỉ phép năm 4 ngày thì ai phê duyệt?",
        gateway,
    )
    update = await planner_mod.planner_node(state)

    assert gateway.plan_calls == 0
    assert "facet.plan" not in [name for name, _ in _tool_rows()]
    assert len(update["facets"]) == 2
    assert update["facets"][0].startswith("Tính đến năm 2026")
    assert update["facets"][1].startswith("Nếu tôi nghỉ phép năm 4 ngày")
    tracker = resolve_facet_tracker({**state, **update})
    assert tracker.facet_texts() == update["facets"]


@pytest.mark.anyio
async def test_planner_facet_flag_off_keeps_legacy_behaviour(monkeypatch, tmp_path):
    gateway = _FakeGateway()
    _setup_planner(monkeypatch, facet_enabled=False)
    state = _planner_state(
        tmp_path,
        "Tính đến năm 2026, thâm niên là bao nhiêu năm và được hưởng bao nhiêu ngày phép năm?",
        gateway,
    )
    update = await planner_mod.planner_node(state)

    assert gateway.plan_calls == 0
    names = [name for name, _ in _tool_rows()]
    assert names == ["memory.recall_context"]
    assert not update.get("facets")
    assert "recalled-project-memory" in update["messages"][1].content


@pytest.mark.anyio
async def test_planner_facet_plan_failure_stays_valid_and_unseeded(monkeypatch, tmp_path):
    gateway = _FakeGateway(plan_fails=True)
    _setup_planner(monkeypatch, facet_enabled=True)
    state = _planner_state(
        tmp_path,
        "Tính đến năm 2026, thâm niên là bao nhiêu năm và được hưởng bao nhiêu ngày phép năm?",
        gateway,
    )
    update = await planner_mod.planner_node(state)

    # Planner output stays valid; recall still landed...
    assert gateway.plan_calls == 1
    assert update["current_turn"] == 0
    assert len(update["messages"]) == 2
    assert "recalled-project-memory" in update["messages"][1].content
    # ...and nothing is seeded, so the pipeline re-plans as before.
    assert not update.get("facets")
    assert resolve_facet_tracker({**state, **update}).facets == []


# ------------------------------------------------------- derived-total groups
# Live failure (QL1 salary/KPI test, 2026-12-15): facets (1) base salary,
# (2) KPI bonus, (3) total income were composed independently; the total
# facet went missing because its inputs live in the sibling facets.
def test_derived_total_facet_groups_all_siblings():
    directive = (
        "Nhân viên ngạch B, thâm niên 6 năm, KPI loại A. Hãy tính: "
        "(1) lương cơ bản là bao nhiêu? (2) tiền thưởng KPI là bao nhiêu? "
        "(3) tổng thu nhập tháng này (lương cơ bản + thưởng KPI) là bao nhiêu?"
    )
    facets = split_facets(directive)
    assert len(facets) == 3
    groups = facet_groups_for_split(facets)
    assert len(set(groups)) == 1 and groups[0] != ""


def test_non_total_split_stays_ungrouped():
    directive = (
        "Nhân viên ngạch A bị trừ điểm đi muộn. Hãy cho biết: "
        "(1) điểm KPI sau trừ và xếp loại? (2) tiền thưởng KPI là bao nhiêu? "
        "(3) có đủ điều kiện xét tăng lương không?"
    )
    facets = split_facets(directive)
    assert len(facets) == 3
    assert facet_groups_for_split(facets) == ["", "", ""]
