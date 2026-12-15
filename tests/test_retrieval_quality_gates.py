"""Bottleneck fixes from the live native-loop test run.

1. A generated ``completion_signal.json`` claiming coverage 1.0 must not
   complete the loop when the best retrieval hit is weak: the validator
   caps scores by measured quality and forces one recovery turn.
2. Short/ambiguous questions must normalize a single ``sdk.retrieve`` to a
   bounded fanout instead of betting the run on one phrasing.
3. After unverified-sentence filtering, a dangling fragment (a lone
   "2. …" item) is not an answer: the filter drops it so the validator's
   safe-refusal path takes over.
"""
from __future__ import annotations

import json
import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import HumanMessage, SystemMessage

from app.services.agent.steps.evidence_io import EvidenceArtifactLoad
from app.services.agent.steps.execution_validator import execution_validator_node
from app.services.agent.steps.reasoner import reasoner_node
from app.services.agent.steps.citation_support import (
    _remove_unverified_sentences,
    is_fragmented_answer,
)
from app.services.agent.steps.reasoning import (
    _build_safe_retrieval_recovery_code,
    _extract_retrieve_query,
    _is_identifier_like_query,
    _is_short_or_nonenglish_query,
    _should_normalize_multifaceted_retrieval,
    _short_query_variants,
)
from tests.test_react_nodes import _async_chunks


def _validator_state(tmp_path: Path, *, recovery_attempted: bool = False) -> dict:
    (tmp_path / "completion_signal.json").write_text(
        json.dumps(
            {"is_complete": True, "coverage_score": 1.0, "confidence_score": 1.0}
        ),
        encoding="utf-8",
    )
    return {
        "task_id": str(uuid.uuid4()),
        "current_turn": 1,
        "max_turns": 10,
        "turns": [
            {
                "generated_code": "hits = await sdk.retrieve('list in Python', limit=8)",
                "returncode": 0,
                "stdout": "",
                "stderr": "",
            }
        ],
        "execution_status": "completed",
        "state_dir": str(tmp_path),
        "evidence_dir": str(tmp_path),
        "selected_evidence": [],
        "selected_evidence_run_id": None,
        "selected_evidence_turn": None,
        "coverage_score": 0.0,
        "confidence_score": 0.0,
        "stagnation_counter": 0,
        "low_retrieval_counter": 0,
        "artifact_recovery_count": 0,
        "artifact_recovery_attempted": recovery_attempted,
        "artifact_recovery_required": False,
        "evidence_reuse_approved": False,
        "is_complete": False,
        "stop_reason": None,
    }


def _load_with_score(score: float):
    return EvidenceArtifactLoad(
        status="completed",
        hits=[{"id": "hit-1", "score": score, "payload": {}}],
        retrieval_count=1,
    )


@pytest.mark.anyio
async def test_validator_caps_self_graded_scores_and_forces_recovery(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(
        "app.services.agent.steps.execution_validator.load_turn_evidence",
        lambda *args, **kwargs: _load_with_score(0.41),
    )
    result = await execution_validator_node(_validator_state(tmp_path))

    assert result["coverage_score"] <= 0.7
    assert result["confidence_score"] <= 0.7
    assert result["is_complete"] is False
    assert result["artifact_recovery_required"] is True
    assert result["retrieval_score"] == pytest.approx(0.41)


@pytest.mark.anyio
async def test_validator_skips_recovery_when_script_would_repeat(
    monkeypatch, tmp_path
):
    # Turn 1 already ran the deterministic normalized fanout template, so
    # the recovery turn would regenerate the identical script (which the
    # reasoner then rejects). The validator must accept current evidence
    # instead of burning a turn on a repeat.
    monkeypatch.setattr(
        "app.services.agent.steps.execution_validator.load_turn_evidence",
        lambda *args, **kwargs: _load_with_score(0.51),
    )
    directive = (
        "Theo mẫu nội quy lao động, thời giờ làm việc buổi sáng và buổi "
        "chiều là mấy giờ? Thời gian nghỉ trưa và nghỉ hàng tuần như thế nào?"
    )
    state = _validator_state(tmp_path)
    state["directive"] = directive
    state["turns"][0]["generated_code"] = _build_safe_retrieval_recovery_code(
        directive
    )
    result = await execution_validator_node(state)

    assert result["coverage_score"] <= 0.7
    assert result["artifact_recovery_required"] is False
    assert result["artifact_recovery_attempted"] is True
    assert result["is_complete"] is True
    assert result["stop_reason"] == "completed"
    assert result["selected_evidence"]


@pytest.mark.anyio
async def test_validator_accepts_completion_after_recovery_attempt(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(
        "app.services.agent.steps.execution_validator.load_turn_evidence",
        lambda *args, **kwargs: _load_with_score(0.41),
    )
    result = await execution_validator_node(
        _validator_state(tmp_path, recovery_attempted=True)
    )
    # Scores stay capped, but no second forced recovery loop.
    assert result["coverage_score"] <= 0.7
    assert result["artifact_recovery_required"] is False
    assert result["is_complete"] is True


@pytest.mark.anyio
async def test_validator_keeps_high_scores_uncapped(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "app.services.agent.steps.execution_validator.load_turn_evidence",
        lambda *args, **kwargs: _load_with_score(0.92),
    )
    result = await execution_validator_node(_validator_state(tmp_path))
    assert result["coverage_score"] == 1.0
    assert result["confidence_score"] == 1.0
    assert result["is_complete"] is True
    assert result["artifact_recovery_required"] is False


def test_short_ambiguous_question_gets_fanout_variants():
    code = "hits = await sdk.retrieve('list in Python', limit=8)"
    extracted = _extract_retrieve_query(code)
    assert extracted == "list in Python"
    variants = _short_query_variants(extracted)
    assert len(variants) >= 2
    assert any("tutorial" in variant for variant in variants)
    # Identifier-like queries (CVE ids, hashes) are never fanout-diluted.
    assert _is_identifier_like_query("CVE-2023-38606") is True
    assert _should_normalize_multifaceted_retrieval(
        "Extract active exploits",
        "results = await sdk.retrieve('CVE-2023-38606')",
    ) is False


def test_short_question_single_retrieve_is_normalized_to_fanout():
    code = "hits = await sdk.retrieve('list in Python', limit=8)"
    assert _should_normalize_multifaceted_retrieval("list trong python", code) is True
    recovery_code = _build_safe_retrieval_recovery_code(
        "list trong python",
        base_query="list in Python",
        variants=_short_query_variants("list in Python"),
    )
    assert "sdk.fanout" in recovery_code
    assert "tutorial" in recovery_code


def test_fanout_vietnamese_base_query_is_extracted_and_normalized():
    # Phase 4 review P1: model-written sdk.fanout with a Vietnamese base
    # query must not bypass short-query normalization (benchmark q01/q04:
    # weak hits from accented single-phrasing queries).
    code = (
        "hits = await sdk.fanout('hàm len() trong Python', "
        "['hàm len() trong Python', 'len() function in Python'], concurrency=2)\n"
    )
    assert _extract_retrieve_query(code) == "hàm len() trong Python"
    assert _should_normalize_multifaceted_retrieval(
        "Theo tài liệu, hàm len() được dùng để làm gì khi làm việc với list?", code
    ) is True


def test_outline_aware_code_is_not_normalized_to_fanout():
    code = (
        "outline = sdk.document_outline()\n"
        "hits = await sdk.retrieve('Thời giờ làm việc', limit=5)\n"
    )
    assert _should_normalize_multifaceted_retrieval(
        "Tài liệu gồm bao nhiêu điều, tên gọi của từng điều là gì?", code
    ) is False


def test_short_query_variants_include_diacritic_folded_form():
    variants = _short_query_variants("hàm len() trong Python")
    assert "ham len() trong Python tutorial" in variants
    assert len(variants) <= 6


def test_vietnamese_query_with_diacritics_is_fanout_eligible():
    assert _is_short_or_nonenglish_query("câu điều kiện trong python") is True
    assert _is_short_or_nonenglish_query("list in Python") is True
    # Context-resolved English follow-ups stay untouched.
    assert _is_short_or_nonenglish_query("explain the second principle") is False
    assert _should_normalize_multifaceted_retrieval(
        "câu điều kiện trong python",
        "hits = await sdk.retrieve('câu điều kiện trong python', limit=8)",
    ) is True


@pytest.mark.anyio
@patch("app.services.llm.gateway.get_llm_gateway")
async def test_reasoner_normalizes_short_question_retrieve_to_fanout(
    mock_get_llm_client,
):
    mock_llm = MagicMock()
    mock_get_llm_client.return_value = mock_llm
    mock_response = MagicMock()
    mock_response.content = (
        "```python\n"
        "hits = await sdk.retrieve('list in Python', limit=8)\n"
        "```"
    )
    mock_llm.stream = MagicMock(return_value=_async_chunks(mock_response.content))

    state = {
        "task_id": "test-short-question",
        "directive": "list trong python",
        "messages": [SystemMessage(content="System instruction template")],
        "turns": [],
        "current_turn": 0,
        "max_turns": 10,
        "state_dir": "/tmp/test",
        "state_files": [],
        "turn_summaries": [],
        "conversation_history": [],
    }
    result = await reasoner_node(state)
    assert "sdk.fanout" in result["_pending_code"]
    assert "tutorial" in result["_pending_code"]


def test_fragmented_answer_detection():
    assert is_fragmented_answer("2. **Các thông tin khác**: Python đa mục đích [1].") is True
    assert is_fragmented_answer("  3) Mục còn lại [1].") is True
    assert is_fragmented_answer("1. Python lists [1].") is False
    assert is_fragmented_answer("Danh sách trong Python là [1].") is False
    assert is_fragmented_answer("") is False


def test_remove_unverified_drops_dangling_numbered_fragment():
    answer = (
        "1. Python lists are ordered collections of items stored in brackets [2].\n"
        "2. **Các thông tin khác về Python**: Python strongly supports multiple programming styles [1]."
    )
    # Item 1 carries the invalid marker [2] and is filtered out; the lone
    # remaining "2." fragment must not be emitted as an answer.
    assert _remove_unverified_sentences(answer, {"2"}) == ""


def test_remove_unverified_keeps_complete_numbered_answer():
    answer = "1. Python lists are ordered collections [1].\n2. They allow duplicates [1]."
    result = _remove_unverified_sentences(answer, set())
    assert result.startswith("1.")
    assert "[1]" in result


@pytest.mark.anyio
async def test_verifier_prompt_covers_hypothetical_and_restated_claims(monkeypatch):
    """Capture the verifier system prompt with a fake gateway: hypothetical
    (counterfactual) claims grounded in cited premises and restatements of
    a prior cited answer must be judgeable as supported derived claims."""
    import uuid as _uuid
    from types import SimpleNamespace

    payloads: list[str] = []

    class _FakeGateway:
        async def complete(self, prepared, messages):
            payloads.append(messages[0].content)
            return SimpleNamespace(
                content='{"supported_claim_ids": ["C0"], "unsupported_claim_ids": []}'
            )

    monkeypatch.setattr(
        "app.services.agent.steps.citation_support.prepare_gateway_call",
        lambda config, caller=None: (_FakeGateway(), object()),
    )
    from app.schemas.dto.source import EvidenceRecord
    from app.services.agent.steps.citation_support import (
        _semantically_unsupported_markers,
    )

    record = EvidenceRecord(
        evidence_id="cit-" + "a" * 24,
        evidence_index=1,
        document_id=_uuid.uuid4(),
        chunk_id=_uuid.uuid4(),
        source_digest="b" * 64,
        page_index=0,
        page_number=1,
        parser_signature="test-parser",
        preview_url="/preview",
    )
    state = {
        "directive": "Nếu nộp muộn 6 ngày thì sao?",
        "final_answer": (
            "Nếu nộp muộn 6 ngày thì tổng số ngày phép còn lại trong năm "
            "sẽ giảm tương ứng so với kế hoạch ban đầu [1]."
        ),
    }
    invalid, unsupported = await _semantically_unsupported_markers(
        state,
        ["1"],
        {1: record},
        {record.evidence_id: [record]},
        {record.evidence_id: "Mỗi năm người lao động được nghỉ phép năm theo chế độ hiện hành của công ty."},
        {"1"},
        config=object(),
    )
    assert unsupported == []
    assert invalid == set()
    assert payloads, "verifier LLM was not consulted"
    prompt = payloads[0]
    assert "hypothetical" in prompt
    assert "restates or rephrases an earlier cited answer" in prompt
    assert "judge derived conclusions by their inputs" in prompt
