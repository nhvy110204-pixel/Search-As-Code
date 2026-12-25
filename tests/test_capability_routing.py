"""Capability routing (AGENT_CAPABILITY_ROUTING_PLAN): pure-unit coverage
for mode definitions, sandbox mounting by mode, slash-command mode
selection, the sandbox-gate predicate, and outcome classification.
No DB/network: registry/mount/commands are pure; the gate predicate and
outcome classifier are exercised with fakes.
"""

import uuid
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, SystemMessage

from app.services.agent.commands import (
    merge_command_mode,
    resolve_command,
    resolve_commands,
)
from app.services.agent.modes.contract import AgentMode, LoopStrategy
from app.services.agent.modes.registry import ModeRegistry, build_default_mode_registry
from app.services.agent.modes.router import ModeRouter
from app.services.agent.tools.mount import (
    ToolMountFlags,
    compose_enabled_tools,
    model_visible_tools,
)
from app.services.agent.runtime.loop import AgentLoopRunner
from app.services.agent.runtime.state import AgentRunState, RunIdentity
from app.services.agent.runtime.stream_bus import StreamBus
from app.services.agent.tools.facet_pipeline import (
    _build_counting_inventory,
    _ungrounded_numbers,
)
from app.services.chat.outcome import _outcome_class
from app.shared.enums import ChatStreamStatus


# ------------------------------------------------------------------ modes

def test_normal_mode_is_simple_pipeline_without_sandbox():
    registry = build_default_mode_registry(["normal", "plan", "sac"])
    normal = registry.get("normal")
    assert normal.id == AgentMode.NORMAL
    assert normal.loop_strategy == LoopStrategy.SIMPLE_PIPELINE
    assert "sandbox.exec" not in normal.tools_used
    assert normal.fallback_route == "direct_rag_fallback"


def test_sac_mode_keeps_legacy_loop_with_sandbox_and_gate():
    registry = build_default_mode_registry(["normal", "plan", "sac"])
    sac = registry.get("sac")
    assert sac.id == AgentMode.SAC
    assert sac.loop_strategy == LoopStrategy.AGENT_LOOP
    assert "sandbox.exec" in sac.tools_used
    assert sac.approval_gates == ("sandbox_exec",)
    assert "reasoner" in sac.stages and "executor" in sac.stages


def test_unknown_mode_fails_closed_to_new_normal():
    registry = build_default_mode_registry(["normal", "plan", "sac"])
    assert registry.get("banana").id == AgentMode.NORMAL
    assert registry.get("banana").loop_strategy == LoopStrategy.SIMPLE_PIPELINE


def test_router_resolves_sac_and_ignores_unknown_request():
    router = ModeRouter(build_default_mode_registry(["normal", "plan", "sac"]))
    assert router.resolve_requested("sac") == "sac"
    assert router.resolve_requested("plan") == "plan"
    assert router.resolve_requested("banana") is None
    snap = router.resolve(state_mode="sac")
    assert snap.mode_id == "sac"
    assert snap.loop_strategy == "agent_loop"


# ------------------------------------------------------------------ mount

def _flags(**overrides):
    base = dict(
        has_documents=True,
        memory_enabled=True,
        tool_calling_enabled=True,
        sandbox_enabled=True,
        facet_pipeline_enabled=True,
        agent_tools_enabled=True,
    )
    base.update(overrides)
    return ToolMountFlags(**base)


def test_mount_allow_sandbox_false_hides_sandbox_exec():
    flags = _flags(allow_sandbox=False)
    assert "sandbox.exec" not in compose_enabled_tools(flags)
    assert "sandbox.exec" not in model_visible_tools(flags)
    # Pipeline tools unaffected.
    assert "facet.plan" in compose_enabled_tools(flags)


def test_mount_allow_sandbox_default_keeps_sandbox_exec():
    flags = _flags()
    assert flags.allow_sandbox is True
    assert "sandbox.exec" in compose_enabled_tools(flags)
    assert "sandbox.exec" in model_visible_tools(flags)


# --------------------------------------------------------------- commands

def test_sac_and_plan_commands_carry_mode():
    sac = resolve_command("sac")
    plan = resolve_command("plan")
    assert sac is not None and sac.available is True and sac.mode == "sac"
    assert plan is not None and plan.available is True and plan.mode == "plan"


def test_merge_command_mode_first_registry_order_wins():
    assert merge_command_mode(resolve_commands(["explain"])) is None
    assert merge_command_mode(resolve_commands(["plan"])) == "plan"
    # Registry order (sac before plan) decides, not client order.
    assert merge_command_mode(resolve_commands(["plan", "sac"])) == "sac"
    assert merge_command_mode(resolve_commands(["sac", "plan"])) == "sac"
    assert merge_command_mode([]) is None


# ------------------------------------------------------------ sandbox gate

def test_sandbox_gate_predicate(monkeypatch):
    from app.services.agent.runtime.loop import AgentLoopRunner

    runner = object.__new__(AgentLoopRunner)

    def state_with(gates):
        return SimpleNamespace(
            mode_snapshot=SimpleNamespace(approval_gates=gates)
        )

    # Flag off: never gates (rollback / default posture).
    monkeypatch.setattr(
        "app.services.agent.runtime.loop.get_runtime_bool",
        lambda key, default=False: False,
    )
    assert runner._sandbox_gate_enabled(state_with(("sandbox_exec",))) is False

    # Flag on but mode declares no sandbox gate: never gates.
    monkeypatch.setattr(
        "app.services.agent.runtime.loop.get_runtime_bool",
        lambda key, default=False: True,
    )
    assert runner._sandbox_gate_enabled(state_with(())) is False
    assert runner._sandbox_gate_enabled(SimpleNamespace(mode_snapshot=None)) is False

    # Flag on + gate declared: gates.
    assert runner._sandbox_gate_enabled(state_with(("sandbox_exec",))) is True


# ---------------------------------------------------------------- outcome

def test_outcome_class_labels():
    completed = {"status": ChatStreamStatus.COMPLETED}
    assert _outcome_class(completed, {"content": "Đáp án [1]"}, {}) == "completed"
    assert (
        _outcome_class(completed, {"content": "Tài liệu chưa đủ thông tin."}, {})
        == "abstained"
    )
    assert (
        _outcome_class(
            completed,
            {"content": "Đáp án [1]"},
            {"execution_mode": "direct_rag_fallback"},
        )
        == "degraded"
    )
    assert (
        _outcome_class({"status": ChatStreamStatus.FAILED}, {"content": ""}, {})
        == "failed"
    )


# ---------------------------------------------------------- protocol repair

class _RepairHost:
    """Scripted host: reasoner turns are replayed from a queue."""

    def __init__(self, reasoner_returns):
        self.reasoner_returns = list(reasoner_returns)
        self.calls: dict[str, int] = {}
        self.seen_last_errors: list = []

    def _count(self, name: str) -> int:
        self.calls[name] = self.calls.get(name, 0) + 1
        return self.calls[name]

    async def planner(self, state, config=None):
        self._count("planner")
        return {"messages": [SystemMessage(content="sys")]}

    async def reasoner(self, state, config=None):
        self._count("reasoner")
        self.seen_last_errors.append(state.get("last_error"))
        return self.reasoner_returns.pop(0)

    async def executor(self, state, config=None):
        self._count("executor")
        return {
            "_pending_code": None,
            "turns": [{"stdout": "ok", "stderr": "", "returncode": 0}],
        }

    async def execution_validator(self, state, config=None):
        self._count("execution_validator")
        return {}

    async def observer(self, state, config=None):
        self._count("observer")
        return {"is_complete": True, "stop_reason": "completed"}

    async def finalizer(self, state, config=None):
        self._count("finalizer")
        return {"final_answer": "done [1]", "selected_evidence": []}

    async def citation_validator(self, state, config=None):
        self._count("citation_validator")
        return {"unverified_claims": None, "validated_evidence": [], "final_answer": state.get("final_answer")}

    async def memory_extractor(self, state, config=None):
        self._count("memory_extractor")
        return {}


def _repair_run_state() -> AgentRunState:
    run_id = uuid.uuid4()
    identity = RunIdentity(
        run_id=run_id,
        task_id=run_id,
        user_id=uuid.uuid4(),
        project_id=uuid.uuid4(),
        response_language="en",
        directive="What does the policy say?",
    )
    values = {
        "task_id": str(run_id),
        "directive": identity.directive,
        "user_id": str(identity.user_id),
        "project_id": str(identity.project_id),
        "messages": [],
        "conversation_history": [],
        "history_evidence": [],
        "history_reuse_approved": False,
        "turns": [],
        "turn_summaries": [],
        "current_turn": 0,
        "max_turns": 10,
        "state_dir": "",
        "evidence_dir": "",
        "state_files": [],
        "selected_evidence": [],
        "selected_evidence_run_id": None,
        "selected_evidence_turn": None,
        "retrieval_artifact_status": "not_run",
        "artifact_recovery_count": 0,
        "artifact_recovery_required": False,
        "artifact_recovery_attempted": False,
        "last_failed_code": None,
        "evidence_reuse_approved": False,
        "execution_status": None,
        "coverage_score": 0.0,
        "confidence_score": 0.0,
        "stagnation_counter": 0,
        "low_retrieval_counter": 0,
        "final_answer": None,
        "evidence": [],
        "evidence_issues": [],
        "validated_evidence": [],
        "citation_validation_results": [],
        "unverified_claims": None,
        "citation_retry_counter": 0,
        "is_complete": False,
        "stop_reason": None,
        "total_sdk_calls": 0,
        "total_tokens": 0,
        "cost_usd": 0.0,
        "_pending_code": None,
    }
    return AgentRunState.from_initial_values(identity, values)


def _routing_on(monkeypatch):
    monkeypatch.setattr(
        "app.services.agent.runtime.loop.get_runtime_bool",
        lambda key, default=False: True if key == "AGENT_CAPABILITY_ROUTING_ENABLED" else default,
    )


@pytest.mark.anyio
async def test_empty_reasoner_turn_gets_one_repair_retry(monkeypatch):
    _routing_on(monkeypatch)
    host = _RepairHost([
        {"_pending_code": None, "_tool_results": [], "messages": [AIMessage(content="thinking only")]},
        {"_pending_code": "print('ok')", "_tool_results": [], "messages": [AIMessage(content="code")]},
    ])
    run_state = _repair_run_state()
    bus = StreamBus(run_id=str(run_state.identity.run_id))
    runner = AgentLoopRunner(host=host, bus=bus)
    result = await runner.run(run_state, config={"configurable": {}})

    assert host.calls["reasoner"] == 2
    assert host.calls.get("executor", 0) == 1
    # Second reasoner turn saw the DeepTutor-style repair feedback.
    second_error = host.seen_last_errors[1] or ""
    assert "only internal reasoning" in second_error
    assert "never resubmit an identical" in second_error
    assert result.values.get("_protocol_repairs_used") == 1


@pytest.mark.anyio
async def test_repair_budget_exhausted_completes_without_looping(monkeypatch):
    _routing_on(monkeypatch)
    empty = {"_pending_code": None, "_tool_results": [], "messages": [AIMessage(content="thinking only")]}
    host = _RepairHost([dict(empty), dict(empty), dict(empty)])
    run_state = _repair_run_state()
    bus = StreamBus(run_id=str(run_state.identity.run_id))
    runner = AgentLoopRunner(host=host, bus=bus)
    await runner.run(run_state, config={"configurable": {}})

    # Initial turn + one repair turn; the second empty turn completes.
    assert host.calls["reasoner"] == 2
    assert host.calls.get("executor", 0) == 0


# ------------------------------------------------------- counting inventory

def test_build_counting_inventory_complete_sequence():
    rec = SimpleNamespace(evidence_id="e1", evidence_index=3)
    contents = {
        "e1": (
            "### Điều 1. Phạm vi áp dụng\n"
            "**Điều 2. Thời giờ làm việc**\n"
            "Điều 3. Nghỉ phép năm.\n"
            "Tham chiếu Điều 9 trong văn bản khác. "
            "## **CHƯƠNG II** . **THỜI GIỜ** ## **Điều 4. ****Ví dụ heading giữa dòng** "
            "nội dung điều 4 nằm ở đây."
        )
    }
    inv = _build_counting_inventory([rec], contents)
    assert inv is not None
    assert [n for _, n, _, _ in inv] == [1, 2, 3, 4]
    assert inv[0][0] == "Điều" and inv[0][3] == 3
    assert "Phạm vi" in inv[0][2]


def test_build_counting_inventory_gap_or_single_returns_none():
    rec = SimpleNamespace(evidence_id="e1", evidence_index=1)
    assert _build_counting_inventory(
        [rec], {"e1": "Điều 1. Một\nĐiều 3. Ba"}
    ) is None
    assert _build_counting_inventory(
        [rec], {"e1": "Điều 1. Một"}
    ) is None
    assert _build_counting_inventory([], {"e1": "Điều 1. Một\nĐiều 2. Hai"}) is None


# ------------------------------------------------------- numeric grounding

def test_ungrounded_numbers_flags_invented_inputs():
    evidence = ["Tạm ứng tối đa bằng 80% dự toán chi phí đã được phê duyệt."]
    draft = "Mức tạm ứng tối đa bằng 100% dự toán chi phí."
    assert _ungrounded_numbers(draft, evidence, "tạm ứng tối đa bao nhiêu") == ["100"]


def test_ungrounded_numbers_allows_grounded_and_derived():
    evidence = ["Phụ cấp ăn trong nước: 250.000 đồng/ngày. Lương 20.000.000 đồng."]
    directive = "đi 3 ngày, thử việc 2 tháng hưởng 85%"
    draft = (
        "Phụ cấp 3 ngày: 250.000 x 3 = 750.000 đồng. "
        "Lương thử việc 85% x 20.000.000 = 17.000.000, tổng 2 tháng là 34.000.000 đồng."
    )
    # 34.000.000 is a chained/derived result (17.000.000 x 2 appears in the
    # draft equation only implicitly) -> may flag; derived-equation numbers
    # with grounded operands must pass.
    bad = _ungrounded_numbers(draft, evidence, directive)
    assert "750.000" not in bad
    assert "17.000.000" not in bad


def test_ungrounded_numbers_chained_sum_derived():
    evidence = ["Đến 5.000.000: 5%. Trên 5.000.000 đến 10.000.000: 10%."]
    directive = "tổng thu nhập 30.000.000, 1 người phụ thuộc 4.400.000"
    draft = "Thuế = 250.000 + 500.000 + 690.000 = 1.440.000 đồng [1]."
    # Operands 500.000/690.000 are themselves derived in the doc example;
    # when present in evidence they ground the chain.
    evidence2 = evidence + ["250.000 + 500.000 + 690.000 = 1.440.000"]
    assert _ungrounded_numbers(draft, evidence2, directive) == []
