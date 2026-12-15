import pytest
import shutil
import tempfile
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch, MagicMock
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from app.services.agent.steps.agent_state import AgentState, TurnSummary
from app.services.agent.steps.planner import planner_node
from app.services.agent.steps.executor import executor_node
from app.services.agent.steps.reasoner import (
    reasoner_node,
    build_working_memory,
    _extract_code_block,
    _same_script,
    _strip_await_on_sync_sdk_calls,
)
from app.services.agent.steps.execution_validator import execution_validator_node
from app.shared.retrieval_artifacts import (
    begin_retrieval_artifact,
    complete_retrieval_artifact,
)


def _async_chunks(text: str):
    async def iterate():
        for start in range(0, len(text), 12):
            yield SimpleNamespace(delta_text=text[start : start + 12])

    return iterate()

def test_extract_code_block():
    # Test valid python block
    code1 = """Here is the code:
```python
import json
print("Hello")
```
Hope it works!"""
    assert _extract_code_block(code1) == 'import json\nprint("Hello")'

    # Test raw code fence
    code2 = """```
import math
print(math.sqrt(4))
```"""
    assert _extract_code_block(code2) == 'import math\nprint(math.sqrt(4))'

    # Test no code block
    assert _extract_code_block("print('hello')") is None


def test_recovery_script_comparison_ignores_formatting_only_changes():
    first = "hits = await sdk.retrieve('query')\nprint(hits)"
    reformatted = "hits=await sdk.retrieve('query')  # retry\nprint(hits)"
    materially_different = "hits = await sdk.retrieve('different query')"

    assert _same_script(first, reformatted)
    assert not _same_script(first, materially_different)


def test_build_working_memory():
    state = {
        "task_id": "test-task-id",
        "directive": "Retrieve CVE info",
        "domain_context": None,
        "constraints": ["limit to 5 hits", "exclude drafts"],
        "messages": [],
        "turns": [],
        "current_turn": 1,
        "max_turns": 5,
        "state_dir": "/tmp/test",
        "state_files": ["step1_results.json"],
        "turn_summaries": [
            TurnSummary(turn=1, action="sdk.retrieve()", outcome="OK")
        ],
        "last_error": "SyntaxError: invalid syntax",
    }
    memory = build_working_memory(state)
    
    assert "Retrieve CVE info" in memory
    assert "limit to 5 hits" in memory
    assert "Turn 1:" in memory
    assert "Action: sdk.retrieve()" in memory
    assert "step1_results.json" in memory
    assert "SyntaxError: invalid syntax" in memory


def test_working_memory_forbids_file_api_bypass_after_open_rejection():
    memory = build_working_memory(
        {
            "directive": "Summarize the document",
            "current_turn": 1,
            "last_error": "AST validation failed:\nBlocked call: open()",
        }
    )
    # The recovery rule must forbid bypassing the blocked open() call.
    assert "do not replace open() with Path.read_text()" in memory
    # It must not suggest another file API as a safe workaround.
    assert "Path.write_text()" not in memory
    # The original validation failure remains visible to the reasoner.
    assert "Blocked call: open()" in memory


def test_strip_await_on_sync_sdk_calls():
    # Observed live: the model awaited sdk.document_outline() for 3 turns.
    code = (
        "outline = await sdk.document_outline()\n"
        "summaries = await sdk.list_document_summaries()\n"
        "ranked = await sdk.rank(hits, top_k=5)\n"
        "hits = await sdk.fanout('q', variants=['v'], concurrency=4)\n"
        "one = await sdk.retrieve('q')\n"
        "parsed = await sdk.llm.parse_jsonl(text)\n"
    )
    fixed = _strip_await_on_sync_sdk_calls(code)
    assert "outline = sdk.document_outline()" in fixed
    assert "summaries = sdk.list_document_summaries()" in fixed
    assert "ranked = sdk.rank(hits, top_k=5)" in fixed
    assert "parsed = sdk.llm.parse_jsonl(text)" in fixed
    # Genuinely async SDK calls keep their await.
    assert "hits = await sdk.fanout('q', variants=['v'], concurrency=4)" in fixed
    assert "one = await sdk.retrieve('q')" in fixed


def test_working_memory_recovery_rule_for_keyerror_on_sdk_shapes():
    memory = build_working_memory(
        {
            "directive": "Count the chapters",
            "current_turn": 1,
            "last_error": "KeyError: 'coverage_score'",
        }
    )
    assert "RECOVERY RULE" in memory
    assert "'coverage'" in memory
    assert "outline[i]['headings']" in memory
    assert "hit.score" in memory


def test_working_memory_recovery_rule_for_awaited_sync_sdk():
    memory = build_working_memory(
        {
            "directive": "Summarize the document",
            "current_turn": 1,
            "last_error": "TypeError: object list can't be used in 'await' expression",
        }
    )
    assert "SYNCHRONOUS" in memory
    assert "sdk.document_outline()" in memory
    assert "without await" in memory


@pytest.mark.anyio
async def test_planner_node_initialization():
    state = {
        "task_id": "test-planner-task",
        "directive": "Extract active exploits",
        "domain_context": "CVE-2023-38606",
        "constraints": ["No system calls"],
    }
    
    res = await planner_node(state)
    
    assert res["current_turn"] == 0
    assert res["max_turns"] == 10
    assert res["coverage_score"] == 0.0
    assert res["is_complete"] is False
    assert res["_pending_code"] is None
    
    # Check that the directory was created
    state_dir = Path(res["state_dir"])
    assert state_dir.exists()
    
    # Check messages
    messages = res["messages"]
    assert len(messages) == 2
    assert isinstance(messages[0], SystemMessage)
    assert isinstance(messages[1], HumanMessage)
    assert "sdk.search.web_many" in messages[0].content
    # Registered-tool hints rendered from the catalog definitions.
    assert "Registered tools (typed equivalents of the SDK calls above)" in messages[0].content
    assert "retrieval.fanout" in messages[0].content
    assert "When to use:" in messages[0].content
    assert "Extract active exploits" in messages[1].content
    assert "CVE-2023-38606" in messages[1].content
    assert "No system calls" in messages[1].content
    
    # Cleanup directory
    shutil.rmtree(state_dir, ignore_errors=True)


@pytest.mark.anyio
@patch("app.services.llm.gateway.get_llm_gateway")
async def test_reasoner_node_execution(mock_get_llm_client):
    # Mock LLM streaming chunks
    mock_llm_instance = MagicMock()
    mock_get_llm_client.return_value = mock_llm_instance
    
    mock_response = MagicMock()
    mock_response.content = """
I will search for the requested CVEs now.
```python
from app.sdk import sdk
results = await sdk.retrieve("CVE-2023-38606")
```
"""
    mock_llm_instance.stream = MagicMock(return_value=_async_chunks(mock_response.content))
    
    # State with system message and initial workspace files
    state = {
        "task_id": "test-reasoner-task",
        "directive": "Extract active exploits",
        "messages": [
            SystemMessage(content="System instruction template"),
            HumanMessage(content="User input")
        ],
        "turns": [],
        "current_turn": 0,
        "max_turns": 10,
        "state_dir": "/tmp/test",
        "state_files": [],
        "turn_summaries": [],
    }
    
    res = await reasoner_node(state)
    
    # Verify mock was called
    mock_llm_instance.stream.assert_called_once()
    
    # Check return state
    assert res["_pending_code"] == 'from app.sdk import sdk\nresults = await sdk.retrieve("CVE-2023-38606")'
    assert len(res["messages"]) == 1
    assert isinstance(res["messages"][0], AIMessage)
    assert "I will search for the requested CVEs now." in res["messages"][0].content


@pytest.mark.anyio
@patch("app.services.llm.gateway.get_llm_gateway")
async def test_reasoner_reraises_llm_failure_when_no_evidence(mock_get_llm_client):
    # Regression (observed live): a 429 from the provider was swallowed and
    # turned into a fake "no code / missing evidence" refusal. The native
    # loop owns the recoverable/terminal mapping, so the reasoner must
    # propagate the LLM error when there is nothing to fall back on.
    from app.core.llm.types import LLMError, LLMFailureCode

    def failing_stream(*args, **kwargs):
        async def iterate():
            raise LLMError(LLMFailureCode.RATE_LIMITED, "429 RESOURCE_EXHAUSTED")
            yield  # pragma: no cover - makes this an async generator

        return iterate()

    mock_llm_instance = MagicMock()
    mock_llm_instance.stream = MagicMock(side_effect=failing_stream)
    mock_get_llm_client.return_value = mock_llm_instance

    state = {
        "task_id": "test-reasoner-429",
        "directive": "Summarize the document",
        "messages": [SystemMessage(content="System instruction template")],
        "turns": [],
        "current_turn": 0,
        "max_turns": 10,
        "state_dir": "/tmp/test",
        "state_files": [],
        "turn_summaries": [],
    }
    with pytest.raises(LLMError):
        await reasoner_node(state)


@pytest.mark.anyio
@patch("app.services.llm.gateway.get_llm_gateway")
async def test_reasoner_llm_failure_with_evidence_stays_graceful(
    mock_get_llm_client,
):
    from app.core.llm.types import LLMError, LLMFailureCode

    def failing_stream(*args, **kwargs):
        async def iterate():
            raise LLMError(LLMFailureCode.SERVER_ERROR, "503")
            yield  # pragma: no cover

        return iterate()

    mock_llm_instance = MagicMock()
    mock_llm_instance.stream = MagicMock(side_effect=failing_stream)
    mock_get_llm_client.return_value = mock_llm_instance

    state = {
        "task_id": "test-reasoner-503-evidence",
        "directive": "Summarize the document",
        "messages": [SystemMessage(content="System instruction template")],
        "turns": [],
        "current_turn": 1,
        "max_turns": 10,
        "state_dir": "/tmp/test",
        "state_files": [],
        "turn_summaries": [],
        "selected_evidence": [{"evidence_id": "ev-1", "content": "grounded"}],
        "selected_evidence_run_id": "test-reasoner-503-evidence",
    }
    res = await reasoner_node(state)
    assert res["_pending_code"] is None


@pytest.mark.anyio
@patch("app.services.llm.gateway.get_llm_gateway")
async def test_reasoner_receives_previous_answer_and_current_translation_request(
    mock_get_llm_client,
):
    llm = MagicMock()
    llm.stream = MagicMock(
        return_value=_async_chunks("I will translate the previous answer without adding facts.")
    )
    mock_get_llm_client.return_value = llm
    state = {
        "task_id": "history-rewrite",
        "directive": "Trả lời lại bằng tiếng Việt",
        "messages": [SystemMessage(content="Search-as-Code instructions")],
        "conversation_history": [
            {"role": "user", "content": "What is the main idea?"},
            {
                "role": "assistant",
                "content": "The book explains three design principles [1].",
                "citations": [{"evidence_index": 1}],
            },
        ],
        "history_evidence": [{"id": "previous-cited-source"}],
        "turns": [],
        "current_turn": 0,
        "max_turns": 10,
        "state_dir": "/tmp/history-rewrite",
        "state_files": [],
        "turn_summaries": [],
    }

    result = await reasoner_node(state)
    human_input = llm.stream.call_args.args[1][1].content

    assert "The book explains three design principles [1]." in human_input
    assert "Original User Directive: Trả lời lại bằng tiếng Việt" in human_input
    assert "translate, rephrase, or simplify" in human_input
    assert result["_pending_code"] is None
    assert result["history_reuse_approved"] is True


@pytest.mark.anyio
@patch("app.services.llm.gateway.get_llm_gateway")
async def test_factual_follow_up_with_history_still_requests_current_evidence(
    mock_get_llm_client,
):
    llm = MagicMock()
    llm.stream = MagicMock(
        return_value=_async_chunks(
            "I will retrieve the evidence for that follow-up.\n"
            "```python\n"
            "from app.sdk import sdk\n"
            "hits = await sdk.retrieve('explain the second principle', limit=5)\n"
            "```"
        )
    )
    mock_get_llm_client.return_value = llm
    state = {
        "task_id": "history-factual-follow-up",
        "directive": "Giải thích ý thứ hai",
        "messages": [SystemMessage(content="Search-as-Code instructions")],
        "conversation_history": [
            {"role": "user", "content": "What is the main idea?"},
            {"role": "assistant", "content": "There are three principles [1]."},
        ],
        "history_evidence": [{"id": "previous-cited-source"}],
        "turns": [],
        "current_turn": 0,
        "max_turns": 10,
        "state_dir": "/tmp/history-factual-follow-up",
        "state_files": [],
        "turn_summaries": [],
    }

    result = await reasoner_node(state)
    human_input = llm.stream.call_args.args[1][1].content

    assert "There are three principles [1]." in human_input
    assert "For a factual follow-up, retrieve evidence" in human_input
    assert result["_pending_code"] == (
        "from app.sdk import sdk\n"
        "hits = await sdk.retrieve('explain the second principle', limit=5)"
    )
    assert result["history_reuse_approved"] is False


@pytest.mark.anyio
async def test_execution_validator_node_pass_through_on_failed_execution():
    state = {
        "current_turn": 1,
        "turns": [
            {
                "turn_number": 1,
                "generated_code": "print('hello')",
                "stdout": "",
                "stderr": "ValueError: sandbox crash",
                "returncode": 1,
                "sdk_calls": 0,
                "state_files": []
            }
        ]
    }
    res = await execution_validator_node(state)
    assert res == {"evidence_reuse_approved": False}


@pytest.mark.anyio
async def test_blocked_open_finalizes_with_prior_same_run_evidence(
    tmp_path, monkeypatch
):
    task_id = "same-run"
    selected_evidence = [{"id": "selected-hit", "metadata": {"document_id": "doc"}}]
    monkeypatch.setattr(
        "app.services.agent.steps.executor.validate_code",
        lambda _code: ["Blocked call: open()"],
    )
    state = {
        "task_id": task_id,
        "state_dir": str(tmp_path),
        "directive": "What is the document about?",
        "current_turn": 1,
        "turns": [],
        "turn_summaries": [],
        "state_files": [],
        "selected_evidence": selected_evidence,
        "selected_evidence_run_id": task_id,
        "selected_evidence_turn": 1,
        "evidence_reuse_approved": False,
    }

    executor_result = await executor_node(
        {**state, "_pending_code": "open(STATE_DIR / 'ranked_hits.json', 'w')"}
    )
    validator_result = await execution_validator_node(
        {**state, **executor_result}
    )

    assert executor_result["execution_status"] == "sandbox_validation_error"
    assert executor_result["is_complete"] is True
    assert executor_result["evidence_reuse_approved"] is True
    assert validator_result["evidence_reuse_approved"] is True
    assert validator_result["is_complete"] is True
    assert executor_result["selected_evidence"] == selected_evidence


@pytest.mark.anyio
async def test_blocked_open_without_prior_evidence_does_not_claim_success(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        "app.services.agent.steps.executor.validate_code",
        lambda _code: ["Blocked call: open()"],
    )
    state = {
        "task_id": "same-run",
        "state_dir": str(tmp_path),
        "current_turn": 1,
        "turns": [],
        "turn_summaries": [],
        "state_files": [],
        "selected_evidence": [],
    }

    executor_result = await executor_node({**state, "_pending_code": "open('file')"})
    assert executor_result["execution_status"] == "sandbox_validation_error"
    assert executor_result["is_complete"] is False
    assert executor_result["evidence_reuse_approved"] is False


@pytest.mark.anyio
async def test_execution_validator_node_calculates_scores():
    with tempfile.TemporaryDirectory() as tmp_dir:
        state_dir = Path(tmp_dir)
        task_id = "test-run"
        hits = [{"id": "hit1", "title": "Doc1", "content": "Text", "score": 0.8}]
        hits_file, artifact = begin_retrieval_artifact(state_dir, task_id, 1)
        complete_retrieval_artifact(hits_file, artifact, hits)
        
        completion_file = state_dir / "completion_signal.json"
        completion_file.write_text(json.dumps({
            "is_complete": True,
            "coverage_score": 0.95,
            "confidence_score": 0.9
        }))
        
        state = {
            "current_turn": 1,
            "task_id": task_id,
            "state_dir": tmp_dir,
            "coverage_score": 0.0,
            "confidence_score": 0.0,
            "turns": [
                {
                    "turn_number": 1,
                    "generated_code": "sdk.retrieve()",
                    "returncode": 0,
                    "sdk_calls": 1
                }
            ]
        }
        
        res = await execution_validator_node(state)
        assert res["evidence_count"] == 1
        assert res["retrieval_score"] == 0.8
        assert res["coverage_score"] == 0.95
        assert res["confidence_score"] == 0.9
        assert res["is_complete"] is True
