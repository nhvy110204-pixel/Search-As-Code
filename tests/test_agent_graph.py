import pytest
import shutil
import hashlib
import json
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch, MagicMock
from app.shared.enums import StopReason
from app.services.rag.citation_evidence import CitationEvidenceService
from app.services.agent.steps.agent_state import AgentState
from app.services.agent.steps.executor import executor_node
from app.services.agent.steps.finalizer import finalizer_node
from app.services.agent.steps.citation_validator import citation_validator_node
from app.services.agent.steps.planner import planner_node
from app.services.agent.steps.reasoner import reasoner_node


def _async_chunks(text: str):
    async def iterate():
        for start in range(0, len(text), 12):
            yield SimpleNamespace(content=text[start : start + 12])

    return iterate()


def _merge(state, partial):
    """Merge one step's partial state the way the native loop does."""
    merged = {**state, **(partial or {})}
    if partial and partial.get("messages"):
        merged["messages"] = list(state.get("messages") or []) + list(partial["messages"])
    return merged


async def _run_search_turn(state, config):
    """Planner -> reasoner -> executor for one search turn."""
    state = _merge(state, await planner_node(state))
    state = _merge(state, await reasoner_node(state, config))
    state = _merge(state, await executor_node(state))
    return state


def _mock_astream_responses(llm, responses):
    """Make a mocked LLM stream the supplied responses in call order.

    The reasoner consumes `llm.astream`, so mocks must provide an async
    iterator per call rather than `ainvoke` results.
    """
    streams = [_async_chunks(response.content) for response in responses]
    llm.astream = MagicMock(side_effect=lambda *_args, **_kwargs: streams.pop(0))


def _citation_source(monkeypatch):
    fixture = Path(__file__).parent / "fixtures" / "documents" / "phase4_page_aware_sample.pdf"
    source = fixture.read_bytes()
    user_id = uuid.uuid4()
    project_id = uuid.uuid4()
    document_id = uuid.uuid4()
    chunk_id = uuid.uuid4()
    digest = hashlib.sha256(source).hexdigest()
    document = SimpleNamespace(
        id=document_id,
        project_id=project_id,
        file_content=source,
        is_compressed=False,
        storage_path=None,
        mime_type="application/pdf",
        file_name=fixture.name,
    )
    chunk = SimpleNamespace(
        id=chunk_id,
        document_id=document_id,
        content="Evidence text from the PDF.",
        source_digest=digest,
        page_index=0,
        crop=None,
        parser_signature="phase7-test-parser",
        asset_type="text",
        image_refs=[],
    )
    project = SimpleNamespace(owner_user_id=user_id)

    class Uow:
        projects = SimpleNamespace(get_project=lambda _project_id: project)
        documents = SimpleNamespace(get=lambda _document_id: document)
        document_chunks = SimpleNamespace(get=lambda _chunk_id: chunk)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

    service = CitationEvidenceService(lambda: Uow())
    monkeypatch.setattr(
        "app.services.agent.steps.finalizer.create_citation_evidence_service",
        lambda: service,
    )
    monkeypatch.setattr(
        "app.services.agent.steps.citation_validator.create_citation_evidence_service",
        lambda: service,
    )
    monkeypatch.setattr(
        "app.services.agent.steps.planner.MemoryService.recall_memories",
        AsyncMock(return_value=[]),
    )
    evidence = {
        "id": str(uuid.uuid4()),
        "title": fixture.name,
        "content": "Evidence text from the PDF.",
        "metadata": {
            "document_id": str(document_id),
            "project_id": str(project_id),
            "chunk_id": str(chunk_id),
            "source_digest": digest,
            "page_index": 0,
            "page_number": 1,
            "parser_signature": "phase7-test-parser",
            "crop": None,
            "asset_type": "text",
            "image_refs": [],
        },
    }
    return str(user_id), str(project_id), evidence


async def _run_citation_graph(tmp_path, monkeypatch, user_id, project_id, evidence):
    class RedisStub:
        def get(self, _key):
            return b"[]"

        def setex(self, *_args):
            return None

    monkeypatch.setattr(
        "app.services.core.redis_service.redis_cache_service",
        SimpleNamespace(redis=RedisStub()),
    )
    state_dir = tmp_path / "citation-state"
    state_dir.mkdir()
    config = {"configurable": {"thread_id": "phase7-citation-test"}}
    state = {
        "task_id": "phase7-citation-test",
        "directive": "Test grounded citation validation",
        "user_id": user_id,
        "project_id": project_id,
        "state_dir": str(state_dir),
        "current_turn": 1,
        "selected_evidence": [evidence],
        "selected_evidence_run_id": "phase7-citation-test",
        "selected_evidence_turn": 1,
        "evidence_reuse_approved": False,
        "citation_retry_counter": 0,
        "unverified_claims": None,
        "stop_reason": None,
        "evidence": [],
        "evidence_issues": [],
        "validated_evidence": [],
        "citation_validation_results": [],
    }
    # Synthesis loop: finalizer -> citation_validator, retrying the
    # finalizer while unverified claims remain (bounded guard).
    for _ in range(4):
        state = _merge(state, await finalizer_node(state, config))
        state = _merge(state, await citation_validator_node(state, config))
        if not state.get("unverified_claims"):
            break
    return state

@pytest.mark.anyio
@patch("app.services.agent.steps.reasoner.get_llm_client")
async def test_agent_graph_full_loop(mock_get_llm_client):
    # Mock LLM instances
    mock_llm_instance = MagicMock()
    mock_get_llm_client.return_value = mock_llm_instance
    
    # We will simulate 2 turns:
    # Turn 1: Reasoner generates a valid python code block to write to state dir
    # Turn 2: Reasoner sees the file on disk and responds with no code block (terminates graph)
    
    response_turn1 = MagicMock()
    response_turn1.content = """
Let me initialize the search and write intermediate findings.
```python
import json

# Write state output inside the sandbox's STATE_DIR workspace (globally injected by executor wrapper)
output_file = STATE_DIR / "findings.json"
output_file.write_text(json.dumps({"cves": ["CVE-2023-38606"], "status": "extracted"}))
print("File written successfully!")
```
"""
    response_turn2 = MagicMock()
    response_turn2.content = "I found the requested Apple kernel CVE info in findings.json. The task is complete."
    
    mock_llm_instance.ainvoke = AsyncMock()
    _mock_astream_responses(mock_llm_instance, [response_turn1, response_turn2])
    
    # Input initial state
    initial_state = {
        "task_id": "test-integration-loop",
        "directive": "Extract active iOS kernel exploits",
        "domain_context": None,
        "constraints": [],
    }
    
    # Run one search turn, then a second reasoner/executor pass where the
    # reasoner writes no code and the executor passes through.
    config = {"configurable": {"thread_id": "test_agent_graph_thread"}}
    final_state = await _run_search_turn(initial_state, config)
    final_state = _merge(final_state, await reasoner_node(final_state, config))
    final_state = _merge(final_state, await executor_node(final_state))
    
    # Print turns for debugging
    if final_state.get("turns"):
        print("\n--- TURN 0 STDOUT ---")
        print(final_state["turns"][0].get("stdout"))
        print("--- TURN 0 STDERR ---")
        print(final_state["turns"][0].get("stderr"))
        print("--- RETURN CODE ---")
        print(final_state["turns"][0].get("returncode"))

    # Assertions
    assert final_state["current_turn"] == 1  # 1 execute turn, turn 2 only thinks and ends
    assert "findings.json" in final_state["state_files"]
    assert len(final_state["turn_summaries"]) == 1
    assert final_state["turn_summaries"][0]["turn"] == 1
    assert "findings.json" in final_state["turns"][0]["state_files"]
    
    # Assert code output was saved in workspace
    state_dir = Path(final_state["state_dir"])
    assert state_dir.exists()
    assert (state_dir / "findings.json").exists()
    
    # Cleanup state workspace
    shutil.rmtree(state_dir, ignore_errors=True)


@pytest.mark.anyio
@patch("app.services.agent.steps.reasoner.get_llm_client")
async def test_agent_graph_sandbox_self_debugging(mock_get_llm_client):
    mock_llm_instance = MagicMock()
    mock_get_llm_client.return_value = mock_llm_instance
    
    # Mock responses:
    # Turn 1: Generates code that will crash at runtime in sandbox
    response_turn1 = MagicMock()
    response_turn1.content = """
Let's run some code that crashes.
```python
raise ValueError("Simulated sandbox crash")
```
"""
    # Turn 2: Reasoner sees the error and terminates by generating no code
    response_turn2 = MagicMock()
    response_turn2.content = "Since the previous code crashed, I will finalize the run."
    
    mock_llm_instance.ainvoke = AsyncMock()
    _mock_astream_responses(mock_llm_instance, [response_turn1, response_turn2])
    
    initial_state = {
        "task_id": "test-sandbox-debug-loop",
        "directive": "Test self-debugging on crash",
        "domain_context": None,
        "constraints": [],
    }
    
    config = {"configurable": {"thread_id": "test_sandbox_debug_thread"}}
    final_state = await _run_search_turn(initial_state, config)
    
    # Assertions
    assert final_state["current_turn"] == 1  # 1 executing turn (failed), turn 2 only thinks and ends
    assert len(final_state["turns"]) == 1
    assert final_state["turns"][0]["returncode"] != 0
    assert "Simulated sandbox crash" in final_state["turns"][0]["stderr"]
    
    # Cleanup state workspace
    state_dir = Path(final_state["state_dir"])
    shutil.rmtree(state_dir, ignore_errors=True)


@pytest.mark.anyio
@patch("app.services.agent.steps.finalizer.get_llm_client")
async def test_agent_graph_citation_self_correction(mock_finalizer_client, monkeypatch, tmp_path):
    user_id, project_id, evidence = _citation_source(monkeypatch)
    mock_finalizer_llm = MagicMock()
    mock_finalizer_client.return_value = mock_finalizer_llm
    response_finalizer_1 = MagicMock()
    response_finalizer_1.content = "According to the document, the zero-day was active [2]."
    response_finalizer_2 = MagicMock()
    response_finalizer_2.content = "According to the document, the zero-day was active [1]."
    mock_finalizer_llm.ainvoke = AsyncMock()
    _mock_astream_responses(
        mock_finalizer_llm, [response_finalizer_1, response_finalizer_2]
    )
    # The citation validator's semantic entailment call is mocked to stay
    # offline; source identity/locator validation above it remains active.
    validator_verifier = MagicMock()
    validator_verifier.ainvoke = AsyncMock(
        side_effect=RuntimeError("offline semantic verifier")
    )
    monkeypatch.setattr(
        "app.services.agent.steps.citation_support.get_llm_client",
        lambda *_args, **_kwargs: validator_verifier,
    )
    final_state = await _run_citation_graph(
        tmp_path, monkeypatch, user_id, project_id, evidence
    )

    assert final_state["citation_retry_counter"] == 1
    assert final_state["final_answer"] == "According to the document, the zero-day was active [1]."
    assert final_state["unverified_claims"] is None
    assert final_state["citation_overall_status"] == "SUPPORTED"
    assert len(final_state["validated_evidence"]) == 1


@pytest.mark.anyio
@patch("app.services.agent.steps.finalizer.get_llm_client")
async def test_agent_graph_citation_fallback_refusal(mock_finalizer_client, monkeypatch, tmp_path):
    user_id, project_id, evidence = _citation_source(monkeypatch)
    mock_finalizer_llm = MagicMock()
    mock_finalizer_client.return_value = mock_finalizer_llm
    response_finalizer_1 = MagicMock()
    response_finalizer_1.content = "Answer with invalid citation [2]."
    response_finalizer_2 = MagicMock()
    response_finalizer_2.content = "Answer with invalid citation [3] again."
    mock_finalizer_llm.ainvoke = AsyncMock()
    _mock_astream_responses(
        mock_finalizer_llm, [response_finalizer_1, response_finalizer_2]
    )
    # Keep the validator's semantic entailment call offline; physical source
    # identity/locator validation still drives the refusal path below.
    validator_verifier = MagicMock()
    validator_verifier.ainvoke = AsyncMock(
        side_effect=RuntimeError("offline semantic verifier")
    )
    monkeypatch.setattr(
        "app.services.agent.steps.citation_support.get_llm_client",
        lambda *_args, **_kwargs: validator_verifier,
    )
    final_state = await _run_citation_graph(
        tmp_path, monkeypatch, user_id, project_id, evidence
    )

    assert final_state["citation_retry_counter"] == 2
    assert final_state["stop_reason"] == StopReason.CITATION_VALIDATION_FAILED
    assert "no documents uploaded" in final_state["final_answer"].lower()
