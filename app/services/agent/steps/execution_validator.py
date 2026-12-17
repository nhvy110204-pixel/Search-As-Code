import ast
import json
import logging
import math
import re
from pathlib import Path
from app.config.settings import settings
from app.services.agent.steps.citation_support import numbers_in_text
from app.services.agent.evidence_registry import EvidenceRegistry, register_sandbox_hits
from app.services.agent.steps.evidence_io import EvidenceArtifactLoad, load_turn_evidence
from app.services.agent.steps.agent_state import AgentState
from app.shared.enums import StopReason

logger = logging.getLogger(__name__)

_RETRIEVAL_METHODS = {"retrieve", "fanout", "web_many", "deep_search"}


async def execution_validator_node(state: AgentState) -> dict:
    """Validate current-turn artifacts and update graph evidence state."""
    current_turn = state.get("current_turn", 0)
    turns = state.get("turns", [])
    latest_turn = turns[-1] if turns else {}

    if state.get("execution_status") == "not_executed":
        return {
            "is_complete": True,
            "stop_reason": state.get("stop_reason") or StopReason.COMPLETED,
        }

    if latest_turn.get("returncode", 0) != 0:
        execution_status = state.get("execution_status", "sandbox_error")
        if execution_status == "sandbox_validation_error":
            logger.info(
                "Sandbox rejected generated code in Turn %d; reusing only previously selected same-run evidence.",
                current_turn,
            )
            validation_error = str(latest_turn.get("stderr", ""))
            unsafe_artifact_access = (
                "Blocked call: open()" in validation_error
                and not state.get("selected_evidence")
            )
            return {
                "retrieval_artifact_status": "validation_error",
                "retrieval_artifact_error": (
                    "unsafe_artifact_access" if unsafe_artifact_access else None
                ),
                "artifact_recovery_required": unsafe_artifact_access,
                "last_failed_code": latest_turn.get("generated_code", ""),
                "evidence_reuse_approved": bool(
                    state.get("evidence_reuse_approved")
                    and state.get("selected_evidence")
                    and state.get("selected_evidence_run_id")
                    == state.get("task_id")
                ),
                "is_complete": bool(state.get("is_complete")),
                "stop_reason": state.get("stop_reason"),
            }
        if execution_status == "artifact_write_error":
            recovery_count = state.get("artifact_recovery_count", 0) + 1
            exhausted = recovery_count > 1
            logger.warning(
                "Retrieval artifact write failed",
                extra={"recovery_count": recovery_count},
            )
            return {
                "retrieval_artifact_status": "invalid",
                "retrieval_artifact_error": "write_error",
                "artifact_recovery_count": recovery_count,
                "artifact_recovery_required": not exhausted,
                "last_failed_code": latest_turn.get("generated_code", ""),
                "evidence_reuse_approved": False,
                "is_complete": exhausted,
                "stop_reason": (
                    StopReason.RETRIEVAL_FAILURE
                    if exhausted
                    else state.get("stop_reason")
                ),
            }
        if execution_status == "retrieval_provider_error":
            logger.warning("Retrieval provider failed during sandbox execution")
            recovery_count = state.get("artifact_recovery_count", 0) + 1
            exhausted = recovery_count > 1
            return {
                "retrieval_artifact_status": "provider_error",
                "retrieval_artifact_error": "provider_error",
                "artifact_recovery_count": recovery_count,
                "artifact_recovery_required": not exhausted,
                "last_failed_code": latest_turn.get("generated_code", ""),
                "is_complete": exhausted,
                "stop_reason": (
                    StopReason.RETRIEVAL_FAILURE
                    if exhausted
                    else state.get("stop_reason")
                ),
                "evidence_reuse_approved": False,
            }
        if state.get("artifact_recovery_attempted"):
            logger.warning(
                "Retrieval artifact recovery attempt failed during sandbox execution"
            )
            return {
                "retrieval_artifact_status": "invalid",
                "retrieval_artifact_error": "recovery_execution_failed",
                "artifact_recovery_required": False,
                "evidence_reuse_approved": False,
                "is_complete": True,
                "stop_reason": StopReason.RETRIEVAL_FAILURE,
            }
        logger.info(
            "Sandbox execution failed in Turn %d; metric checks skipped.",
            current_turn,
        )
        return {"evidence_reuse_approved": False}

    if not latest_turn.get("generated_code"):
        logger.info("Reasoner requested finalization in Turn %d.", current_turn)
        return {
            "is_complete": True,
            "stop_reason": state.get("stop_reason") or StopReason.COMPLETED,
        }

    evidence_dir = state.get("evidence_dir") or state.get("state_dir")
    workspace_dir = state.get("state_dir")
    run_id = state.get("task_id")
    artifact_result = EvidenceArtifactLoad(status="missing", hits=[])
    if evidence_dir and run_id and current_turn > 0:
        artifact_result = load_turn_evidence(
            Path(evidence_dir),
            str(run_id),
            current_turn,
        )

    code = latest_turn.get("generated_code", "")
    if artifact_result.status == "missing" and _contains_retrieval_call(code):
        artifact_result = EvidenceArtifactLoad(
            status="invalid",
            hits=[],
            error_types=("missing",),
        )
    elif artifact_result.status == "missing" and state.get(
        "artifact_recovery_attempted"
    ):
        artifact_result = EvidenceArtifactLoad(
            status="invalid",
            hits=[],
            error_types=("recovery_omitted_retrieval",),
        )

    if artifact_result.status == "partial" and not settings.ALLOW_PARTIAL_EVIDENCE:
        # evidence_io reports "partial" as data; accepting it is a graph policy
        # decision. With partial evidence disabled, route the turn through the
        # same recovery path as a provider failure instead of using the hits.
        logger.warning(
            "Partial retrieval evidence rejected by policy",
            extra={"error_type": "partial_evidence_disabled"},
        )
        artifact_result = EvidenceArtifactLoad(
            status="provider_error",
            hits=[],
            retrieval_count=artifact_result.retrieval_count,
            error_types=("partial_evidence_disabled",),
            degraded=True,
            variant_status=dict(artifact_result.variant_status),
        )

    if artifact_result.status in {"invalid", "provider_error", "failed"}:
        recovery_count = state.get("artifact_recovery_count", 0) + 1
        exhausted = (
            state.get("artifact_recovery_attempted", False)
            or recovery_count > 1
        )
        error_name = (
            artifact_result.error_types[0]
            if artifact_result.error_types
            else artifact_result.status
        )
        logger.warning(
            "Retrieval artifact rejected",
            extra={"error_type": error_name, "recovery_count": recovery_count},
        )
        return {
            "retrieval_artifact_status": artifact_result.status,
            "retrieval_artifact_error": error_name,
            "artifact_recovery_count": recovery_count,
            "artifact_recovery_required": not exhausted,
            "last_failed_code": code,
            "selected_evidence": [],
            "selected_evidence_run_id": None,
            "selected_evidence_turn": None,
            "evidence_reuse_approved": False,
            "is_complete": exhausted,
            "stop_reason": (
                StopReason.RETRIEVAL_FAILURE
                if exhausted
                else state.get("stop_reason")
            ),
        }

    selected_evidence = state.get("selected_evidence", [])
    selected_run_id = state.get("selected_evidence_run_id")
    selected_turn = state.get("selected_evidence_turn")
    evidence_count = 0
    retrieval_score = 0.0
    max_retrieval_score = 0.0
    low_retrieval_counter = state.get("low_retrieval_counter", 0)
    old_coverage = state.get("coverage_score", 0.0)
    coverage_score = old_coverage
    confidence_score = state.get("confidence_score", 0.0)
    stagnation_counter = state.get("stagnation_counter", 0)
    is_complete = state.get("is_complete", False)
    stop_reason = state.get("stop_reason")

    if artifact_result.status in {"completed", "partial", "empty"}:
        selected_evidence = artifact_result.hits
        selected_run_id = str(run_id)
        selected_turn = current_turn
        evidence_count = len(selected_evidence)
        scores = [
            float(hit["score"])
            for hit in selected_evidence
            if isinstance(hit, dict)
            and isinstance(hit.get("score"), (int, float))
            and math.isfinite(float(hit["score"]))
        ]
        retrieval_score = sum(scores) / len(scores) if scores else 0.0
        max_retrieval_score = max(scores) if scores else 0.0

    signal_declared_complete = False
    if workspace_dir:
        completion_file = Path(workspace_dir) / "completion_signal.json"
        if completion_file.exists():
            try:
                signal = json.loads(completion_file.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError) as exc:
                logger.warning(
                    "Unable to read completion signal",
                    extra={"error_type": type(exc).__name__},
                )
            else:
                if isinstance(signal, dict):
                    try:
                        coverage_score = float(
                            signal.get("coverage_score", old_coverage)
                        )
                        confidence_score = float(
                            signal.get("confidence_score", confidence_score)
                        )
                    except (TypeError, ValueError):
                        logger.warning("Invalid completion signal score types")
                    else:
                        if "is_complete" in signal:
                            is_complete = bool(signal["is_complete"])
                            signal_declared_complete = is_complete

    # Self-graded completion signals are not trusted over measured retrieval
    # quality: generated code routinely claims coverage/confidence 1.0 even
    # when the best hit is weak or off-topic, which used to end the loop
    # after a single irrelevant retrieval. Cap the scores by the best hit
    # score and, on the first low-quality turn, force one recovery turn
    # (bounded fanout via the reasoner) instead of completing.
    recovery_required = False
    recovery_would_repeat = False
    if artifact_result.status in {"completed", "partial"} and selected_evidence:
        quality_cap: float | None = None
        if max_retrieval_score < 0.35:
            quality_cap = 0.45
        elif max_retrieval_score < 0.55:
            quality_cap = 0.7
        if quality_cap is not None:
            coverage_score = min(coverage_score, quality_cap)
            confidence_score = min(confidence_score, quality_cap)
            max_turns = int(state.get("max_turns", 10) or 10)
            if not state.get("artifact_recovery_attempted") and current_turn < max_turns:
                if _recovery_script_would_repeat(
                    str(state.get("directive") or ""), code
                ):
                    # The reasoner's normalized recovery script is identical
                    # to this turn's code, so a recovery turn would burn an
                    # LLM call only to be rejected as a repeat and return the
                    # same hits. Accept the current evidence instead.
                    recovery_would_repeat = True
                    is_complete = True
                    stop_reason = StopReason.COMPLETED
                    logger.info(
                        "Low retrieval quality (max_score=%.2f) but recovery "
                        "script would repeat this turn; accepting current "
                        "evidence without a recovery turn",
                        max_retrieval_score,
                    )
                else:
                    recovery_required = True
                    is_complete = False
                    stop_reason = None
                    logger.info(
                        "Low retrieval quality (max_score=%.2f) caps scores and "
                        "forces one recovery turn",
                        max_retrieval_score,
                    )

    if current_turn > 1:
        if coverage_score <= old_coverage:
            stagnation_counter += 1
        else:
            stagnation_counter = 0

    # Compute completion (Phase 4 review): a turn that answered by running
    # code over input data grounded in the directive/history — with no
    # retrieval call — produces proof in its stdout, not in evidence hits.
    # Without this path the loop stagnates and refuses even when the
    # computed result is sitting in the sandbox output. Eligibility is
    # deliberately narrow: stdout must be non-empty and every numeric
    # literal in the code must be grounded in the directive, the
    # conversation history, or retrieved evidence. The model's own
    # completion_signal is deliberately NOT required: it is self-reported
    # either way, while stdout is executed fact (benchmark q05: correct
    # stdout, no signal file, still refused). A computation over invented
    # inputs remains ineligible and goes through evidence validation
    # (and refusal) as before.
    _ = signal_declared_complete
    compute_completed = False
    compute_stdout = ""
    if (
        artifact_result.status == "missing"
        and not _contains_retrieval_call(code)
        and str(latest_turn.get("stdout") or "").strip()
        and _compute_inputs_grounded(code, state)
    ):
        compute_completed = True
        compute_stdout = str(latest_turn.get("stdout") or "")
        coverage_score = 1.0
        confidence_score = 0.9
        is_complete = True
        stop_reason = StopReason.COMPLETED
        stagnation_counter = 0
        logger.info(
            "Compute completion accepted (Turn %d): executed stdout is the proof artifact",
            current_turn,
        )

    if artifact_result.status == "empty":
        is_complete = True
        stop_reason = StopReason.INSUFFICIENT_EVIDENCE
    elif artifact_result.status in {"completed", "partial"} and artifact_result.retrieval_count > 0:
        if retrieval_score < 0.25:
            low_retrieval_counter += 1
            if low_retrieval_counter >= 2:
                is_complete = True
                stop_reason = StopReason.INSUFFICIENT_EVIDENCE
    elif (
        artifact_result.status == "missing"
        and selected_evidence
        and not state.get("evidence_reuse_approved")
    ):
        # A previous turn's evidence needs an explicit reasoning decision before finalization.
        is_complete = False

    if artifact_result.degraded and not selected_evidence and not is_complete:
        # Degraded fanout without compensating evidence is a retrieval failure,
        # not a successful completion signal.
        is_complete = True
        stop_reason = StopReason.RETRIEVAL_FAILURE

    logger.info(
        "Execution Validator (Turn %d): artifact_status=%s, evidence_count=%d, retrieval_score=%.2f",
        current_turn,
        artifact_result.status,
        evidence_count,
        retrieval_score,
    )

    # T3: sandbox-ingested hits pass through the single EvidenceRegistry
    # registration point (tracking/dedupe; public citation indexes remain
    # CitationEvidenceService-assigned and are not renumbered here).
    from app.services.admin.runtime_config_service import get_runtime_bool
    evidence_registry_state = state.get("evidence_registry_state")
    if get_runtime_bool("AGENT_TOOLS_ENABLED", True) and artifact_result.status in {
        "completed", "partial"
    } and selected_evidence:
        try:
            _registry = EvidenceRegistry.from_state(
                evidence_registry_state if isinstance(evidence_registry_state, dict) else None
            )
            register_sandbox_hits(_registry, list(selected_evidence))
            evidence_registry_state = _registry.to_state()
        except Exception:
            logger.warning("EvidenceRegistry ingest failed (non-fatal)", exc_info=True)

    return {
        "selected_evidence": selected_evidence,
        "selected_evidence_run_id": selected_run_id,
        "selected_evidence_turn": selected_turn,
        **(
            {"evidence_registry_state": evidence_registry_state}
            if isinstance(evidence_registry_state, dict)
            else {}
        ),
        "retrieval_artifact_status": artifact_result.status,
        "retrieval_artifact_error": None,
        "artifact_recovery_count": state.get("artifact_recovery_count", 0),
        "artifact_recovery_required": recovery_required,
        "artifact_recovery_attempted": bool(state.get("artifact_recovery_attempted")) or recovery_required or recovery_would_repeat,
        "last_failed_code": code if recovery_required else state.get("last_failed_code"),
        "evidence_reuse_approved": state.get("evidence_reuse_approved", False),
        "evidence_count": evidence_count,
        "retrieval_score": retrieval_score,
        "coverage_score": coverage_score,
        "confidence_score": confidence_score,
        "low_retrieval_counter": low_retrieval_counter,
        "stagnation_counter": stagnation_counter,
        "is_complete": is_complete,
        "stop_reason": stop_reason,
        "compute_completed": compute_completed,
        "compute_turn": current_turn if compute_completed else 0,
        "compute_stdout": compute_stdout if compute_completed else "",
        "compute_code": code if compute_completed else "",
    }


def _numeric_literals(code: str) -> list[float]:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    values: list[float] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, (int, float))
            and not isinstance(node.value, bool)
        ):
            values.append(float(node.value))
    return values


def _compute_string_data_grounded(code: str, corpus_text: str) -> bool:
    """String literals used as data (elements of list/tuple/set literals or
    dict values) must appear in the grounded corpus. Print labels and other
    cosmetic strings are excluded — they are output formatting, not input
    data (Phase 4 review P2: numeric-only grounding let invented text data
    slip through)."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    corpus_lower = (corpus_text or "").casefold()
    data_strings: list[str] = []
    for node in ast.walk(tree):
        candidates: list[ast.AST] = []
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            candidates = list(node.elts)
        elif isinstance(node, ast.Dict):
            candidates = list(node.values)
        for candidate in candidates:
            if (
                isinstance(candidate, ast.Constant)
                and isinstance(candidate.value, str)
                and len(candidate.value.strip()) >= 2
            ):
                data_strings.append(candidate.value)
    return all(s.casefold() in corpus_lower for s in data_strings)


def _compute_inputs_grounded(code: str, state: AgentState) -> bool:
    """Every non-trivial numeric literal — and every data string literal —
    in the compute code must appear in the directive, the conversation
    history, or retrieved evidence. Computation over input data the model
    invented is not eligible for compute completion. Code with no numeric
    literals (no grounded data at all) is likewise ineligible: retrieval
    remains the path."""
    literals = [v for v in _numeric_literals(code) if v not in (0.0, 1.0)]
    if not literals:
        return False
    corpus_parts = [str(state.get("directive") or "")]
    for item in state.get("conversation_history") or []:
        if isinstance(item, dict):
            corpus_parts.append(str(item.get("content") or ""))
    for hit in state.get("selected_evidence") or []:
        if isinstance(hit, dict):
            corpus_parts.append(str(hit.get("content") or ""))
    corpus_text = "\n".join(corpus_parts)
    grounded_numbers = numbers_in_text(corpus_text)
    if not all(round(v, 6) in grounded_numbers for v in literals):
        return False
    return _compute_string_data_grounded(code, corpus_text)


def _recovery_script_would_repeat(directive: str, code: str) -> bool:
    """True when the reasoner's normalized recovery script equals ``code``.

    Mirrors the normalization branch in ``reasoner_node``: when the current
    turn's code was already normalized to the deterministic recovery
    template, the recovery turn can only regenerate the identical script
    (which the reasoner then rejects as a repeat). Retrieval is
    deterministic, so the recovery turn cannot change the hits.
    """
    try:
        from app.services.agent.steps.reasoning import (
            _build_safe_retrieval_recovery_code,
            _extract_retrieve_query,
            _is_identifier_like_query,
            _is_short_or_nonenglish_query,
            _same_script,
            _should_normalize_multifaceted_retrieval,
            _short_query_variants,
        )
    except Exception:
        return False
    if not _should_normalize_multifaceted_retrieval(directive, code):
        return False
    extracted = _extract_retrieve_query(code or "")
    if (
        extracted
        and _is_short_or_nonenglish_query(extracted)
        and not _is_identifier_like_query(extracted)
    ):
        recovery_code = _build_safe_retrieval_recovery_code(
            directive,
            base_query=extracted,
            variants=_short_query_variants(extracted),
        )
    else:
        recovery_code = _build_safe_retrieval_recovery_code(directive)
    return _same_script(recovery_code, code)


def _contains_retrieval_call(code: str) -> bool:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr not in _RETRIEVAL_METHODS:
            continue
        value = node.func.value
        while isinstance(value, ast.Attribute):
            value = value.value
        if isinstance(value, ast.Name) and value.id == "sdk":
            return True
    return False


__all__ = ["execution_validator_node"]
