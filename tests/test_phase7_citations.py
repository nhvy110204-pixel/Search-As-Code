from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.services.agent.steps.citation_validator import citation_validator_node
from app.services.agent.steps.finalizer import finalizer_node
from app.services.agent.steps.evidence_io import load_turn_evidence
from app.schemas.dto.source import EvidenceRecord, SourceRefResponse
from app.services.agent.runtime.sse_payloads import hit_matches_evidence
from app.services.rag.citation_evidence import CitationEvidenceService
from app.services.rag.citation_manager import CitationManager
from app.shared.retrieval_artifacts import (
    begin_retrieval_artifact,
    complete_retrieval_artifact,
)
from app.shared.enums import CitationValidationStatus
from unittest.mock import AsyncMock, MagicMock

FIXTURE = Path(__file__).parent / "fixtures" / "documents" / "phase4_page_aware_sample.pdf"


def _setup():
    source = FIXTURE.read_bytes()
    user_id = uuid4()
    project_id = uuid4()
    document_id = uuid4()
    chunk_id = uuid4()
    digest = hashlib.sha256(source).hexdigest()
    document = SimpleNamespace(
        id=document_id,
        project_id=project_id,
        file_content=source,
        is_compressed=False,
        storage_path=None,
        mime_type="application/pdf",
        file_name=FIXTURE.name,
    )
    chunk = SimpleNamespace(
        id=chunk_id,
        document_id=document_id,
        content="Authoritative source chunk content.",
        source_digest=digest,
        page_index=0,
        crop=None,
        parser_signature="phase7-parser",
        asset_type="table",
        image_refs=["figure-1"],
    )
    project = SimpleNamespace(owner_user_id=user_id)
    repos = {
        "projects": SimpleNamespace(get_project=lambda _id: project),
        "documents": SimpleNamespace(get=lambda _id: document),
        "document_chunks": SimpleNamespace(get=lambda _id: chunk),
    }

    class Uow:
        def __init__(self):
            self.__dict__.update(repos)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

    service = CitationEvidenceService(lambda: Uow())
    raw_hit = {
        "id": str(uuid4()),
        "title": FIXTURE.name,
        "content": "Fixture evidence",
        "score": 0.9,
        "metadata": {
            "document_id": str(document_id),
            "project_id": str(project_id),
            "chunk_id": str(chunk_id),
            "source_digest": digest,
            "page_index": 0,
            "page_number": 1,
            "crop": None,
            "parser_signature": "phase7-parser",
            "asset_type": "table",
            "image_refs": ["figure-1"],
            "source_schema_version": 1,
        },
    }
    return service, repos, user_id, project_id, document, chunk, raw_hit


def _finalizer_state(tmp_path, project_id, hits, user_id=None):
    state_dir = tmp_path / "finalizer-state"
    state_dir.mkdir(parents=True)
    run_id = str(uuid4())
    return {
        "task_id": run_id,
        "state_dir": str(state_dir),
        "current_turn": 1,
        "selected_evidence": hits,
        "selected_evidence_run_id": run_id,
        "selected_evidence_turn": 1,
        "evidence_reuse_approved": False,
        "project_id": str(project_id),
        "user_id": str(user_id or uuid4()),
        "directive": "Test evidence filtering",
        "final_answer": None,
        "unverified_claims": None,
        "stop_reason": None,
    }


def _async_chunks(text: str):
    async def iterate():
        for start in range(0, len(text), 12):
            yield SimpleNamespace(delta_text=text[start : start + 12])

    return iterate()


def _mock_finalizer(monkeypatch, response_text="Answer [1]"):
    llm = MagicMock()
    llm.stream = MagicMock(return_value=_async_chunks(response_text))
    monkeypatch.setattr("app.services.llm.gateway.get_llm_gateway", lambda: llm)
    monkeypatch.setattr(
        "app.services.core.redis_service.redis_cache_service",
        SimpleNamespace(redis=SimpleNamespace(get=lambda _key: b"[]", setex=lambda *_args: None)),
    )
    return llm


def test_evidence_identity_and_mapping_are_stable_and_public_safe():
    service, _, _, project_id, _, _, raw_hit = _setup()
    first, first_issues = service.prepare_evidence([raw_hit], project_id=str(project_id))
    second, second_issues = service.prepare_evidence([raw_hit], project_id=str(project_id))

    assert not first_issues and not second_issues
    assert first[0].evidence_id == second[0].evidence_id
    assert str(first[0].document_id) == raw_hit["metadata"]["document_id"]
    assert str(first[0].chunk_id) == raw_hit["metadata"]["chunk_id"]
    assert first[0].source_digest == raw_hit["metadata"]["source_digest"]
    assert first[0].page_index == 0
    assert first[0].page_number == 1
    assert "pages/0" in first[0].preview_url
    assert first[0].asset_type == "table"
    assert first[0].image_refs == ["figure-1"]
    public = first[0].model_dump()
    assert not {"file_path", "storage_path", "file_content", "embedding"} & public.keys()

    cropped = json.loads(json.dumps(raw_hit))
    cropped["metadata"]["crop"] = [0.0, 0.0, 0.5, 0.5]
    cropped_evidence, crop_issues = service.prepare_evidence(
        [cropped],
        project_id=str(project_id),
    )
    assert not crop_issues
    assert cropped_evidence[0].evidence_id != first[0].evidence_id
    assert cropped_evidence[0].crop == (0.0, 0.0, 0.5, 0.5)


def _batch_crop_repo(repos, chunk):
    """Swap the fake chunk repo for one exposing the batch-by-ids method."""
    calls = []

    def get_chunks_by_ids(chunk_ids):
        calls.append(list(chunk_ids))
        return [chunk]

    repos["document_chunks"] = SimpleNamespace(
        get_chunks_by_ids=get_chunks_by_ids,
        get=lambda _id: chunk,
    )
    return calls


def test_prepare_evidence_fills_missing_crop_from_database():
    service, repos, _, project_id, _, chunk, raw_hit = _setup()
    chunk.crop = [0.1, 0.2, 0.6, 0.8]
    calls = _batch_crop_repo(repos, chunk)
    assert raw_hit["metadata"]["crop"] is None

    records, issues = service.prepare_evidence([raw_hit], project_id=str(project_id))

    assert not issues
    assert len(records) == 1
    assert records[0].crop == (0.1, 0.2, 0.6, 0.8)
    assert "crop=" in records[0].preview_url
    # One batch query for the single missing chunk, not a per-hit lookup.
    assert calls == [[chunk.id]]

    # The filled evidence matches the stale Qdrant hit (crop=None) again,
    # while a differing non-None crop or identity still does not match.
    assert hit_matches_evidence(raw_hit, records[0])
    wrong_crop = json.loads(json.dumps(raw_hit))
    wrong_crop["metadata"]["crop"] = [0.0, 0.0, 0.5, 0.5]
    assert not hit_matches_evidence(wrong_crop, records[0])
    wrong_document = json.loads(json.dumps(raw_hit))
    wrong_document["metadata"]["document_id"] = str(uuid4())
    assert not hit_matches_evidence(wrong_document, records[0])


def test_prepare_evidence_keeps_existing_crop_without_database_lookup():
    service, repos, _, project_id, _, chunk, raw_hit = _setup()
    chunk.crop = [0.1, 0.1, 0.2, 0.2]
    calls = _batch_crop_repo(repos, chunk)
    cropped = json.loads(json.dumps(raw_hit))
    cropped["metadata"]["crop"] = [0.0, 0.0, 0.5, 0.5]

    records, issues = service.prepare_evidence([cropped], project_id=str(project_id))

    assert not issues
    assert records[0].crop == (0.0, 0.0, 0.5, 0.5)
    assert calls == []


def test_prepare_evidence_without_database_crop_keeps_none_and_creates_evidence():
    service, repos, _, project_id, _, chunk, raw_hit = _setup()
    chunk.crop = None
    _batch_crop_repo(repos, chunk)

    records, issues = service.prepare_evidence([raw_hit], project_id=str(project_id))

    assert not issues
    assert len(records) == 1
    assert records[0].crop is None


def test_prepare_evidence_does_not_fill_crop_from_mismatched_chunk():
    service, repos, _, project_id, _, chunk, raw_hit = _setup()
    chunk.crop = [0.1, 0.2, 0.6, 0.8]
    chunk.document_id = uuid4()
    _batch_crop_repo(repos, chunk)

    records, issues = service.prepare_evidence([raw_hit], project_id=str(project_id))

    assert not issues
    assert len(records) == 1
    assert records[0].crop is None


def test_missing_identity_invalid_crop_and_missing_locator_are_rejected():
    service, _, _, project_id, _, _, raw_hit = _setup()
    missing_identity = json.loads(json.dumps(raw_hit))
    del missing_identity["metadata"]["chunk_id"]
    invalid_crop = json.loads(json.dumps(raw_hit))
    invalid_crop["metadata"]["crop"] = [0.1, 0.1, 1.2, 0.9]
    missing_page = json.loads(json.dumps(raw_hit))
    missing_page["metadata"]["page_index"] = None

    records, issues = service.prepare_evidence(
        [missing_identity, invalid_crop, missing_page],
        project_id=str(project_id),
    )
    assert records == []
    assert [issue["evidence_index"] for issue in issues] == [1, 2, 3]
    assert all(
        issue["status"] == CitationValidationStatus.INVALID_REFERENCE.value
        for issue in issues
    )
    with pytest.raises(ValueError):
        SourceRefResponse(
            document_id=uuid4(),
            source_digest="a" * 64,
            crop=(0.2, 0.2, 0.1, 0.9),
        )


def test_prepare_evidence_rejects_non_dict_items_without_renumbering():
    service, _, _, project_id, _, _, valid_hit = _setup()
    invalid_items = ["PRIVATE RAW STRING", ["PRIVATE", "LIST"], 42, None]

    records, issues = service.prepare_evidence(
        [*invalid_items, valid_hit],
        project_id=str(project_id),
    )

    assert [issue["evidence_index"] for issue in issues] == [1, 2, 3, 4]
    assert all(
        issue["status"] == CitationValidationStatus.INVALID_REFERENCE.value
        for issue in issues
    )
    assert all(
        "PRIVATE" not in issue["reason"]
        and "42" not in issue["reason"]
        and issue["reason"] == "Evidence item must be an object"
        for issue in issues
    )
    assert len(records) == 1
    assert records[0].evidence_index == 5


@pytest.mark.anyio
async def test_finalizer_ignores_non_dict_items_and_keeps_original_evidence_index(
    tmp_path, monkeypatch
):
    service, _, user_id, project_id, _, _, valid_hit = _setup()
    valid_hit["content"] = "VALID EVIDENCE AT ORIGINAL INDEX FIVE"
    monkeypatch.setattr(
        "app.services.agent.steps.finalizer.create_citation_evidence_service",
        lambda: service,
    )
    llm = _mock_finalizer(monkeypatch)
    state = _finalizer_state(
        tmp_path,
        project_id,
        ["PRIVATE RAW STRING", ["PRIVATE", "LIST"], 42, None, valid_hit],
        user_id,
    )

    result = await finalizer_node(state)
    prompt = llm.stream.call_args.args[1][1].content

    assert "PRIVATE" not in prompt
    assert "Authoritative source chunk content." in prompt
    assert "VALID EVIDENCE AT ORIGINAL INDEX FIVE" not in prompt
    assert "[5] Source:" in prompt
    assert "[1] Source:" not in prompt
    assert [record.evidence_index for record in result["evidence"]] == [5]


def test_same_source_duplicate_is_ambiguous_not_arbitrarily_selected():
    service, _, _, project_id, _, _, raw_hit = _setup()
    records, issues = service.prepare_evidence(
        [raw_hit, raw_hit],
        project_id=str(project_id),
    )
    assert records == []
    assert [issue["status"] for issue in issues] == [
        CitationValidationStatus.AMBIGUOUS_REFERENCE.value,
        CitationValidationStatus.AMBIGUOUS_REFERENCE.value,
    ]


@pytest.mark.anyio
async def test_finalizer_excludes_wrong_project_evidence_from_llm_prompt(
    tmp_path, monkeypatch
):
    service, _, user_id, project_id, _, _, valid_hit = _setup()
    wrong_project_hit = json.loads(json.dumps(valid_hit))
    wrong_project_hit["metadata"]["project_id"] = str(uuid4())
    wrong_project_hit["content"] = "FOREIGN PROJECT SECRET EVIDENCE"
    monkeypatch.setattr(
        "app.services.agent.steps.finalizer.create_citation_evidence_service",
        lambda: service,
    )
    llm = _mock_finalizer(monkeypatch)

    state = _finalizer_state(tmp_path, project_id, [wrong_project_hit, valid_hit], user_id)
    result = await finalizer_node(state)
    prompt = llm.stream.call_args.args[1][1].content

    assert "FOREIGN PROJECT SECRET EVIDENCE" not in prompt
    assert "Authoritative source chunk content." in prompt
    assert "[2] Source:" in prompt
    assert "[1] Source:" not in prompt
    assert [item.evidence_index for item in result["evidence"]] == [2]


@pytest.mark.anyio
@pytest.mark.parametrize("invalid_field", ["chunk_id", "page_index"])
async def test_finalizer_excludes_evidence_missing_identity_or_locator(
    tmp_path, monkeypatch, invalid_field
):
    service, _, user_id, project_id, _, _, hit = _setup()
    invalid_hit = json.loads(json.dumps(hit))
    invalid_hit["content"] = "MUST NOT REACH LLM"
    if invalid_field == "chunk_id":
        del invalid_hit["metadata"]["chunk_id"]
    else:
        invalid_hit["metadata"]["page_index"] = None
    monkeypatch.setattr(
        "app.services.agent.steps.finalizer.create_citation_evidence_service",
        lambda: service,
    )
    llm = _mock_finalizer(monkeypatch)

    state = _finalizer_state(tmp_path, project_id, [invalid_hit], user_id)
    result = await finalizer_node(state)

    assert llm.stream.call_count == 0
    assert "MUST NOT REACH LLM" not in result["final_answer"]
    assert result["evidence"] == []


@pytest.mark.anyio
async def test_finalizer_excludes_duplicate_ambiguous_sources_from_prompt(
    tmp_path, monkeypatch
):
    service, _, user_id, project_id, _, _, first_hit = _setup()
    duplicate_hit = json.loads(json.dumps(first_hit))
    first_hit["content"] = "AMBIGUOUS SOURCE FIRST COPY"
    duplicate_hit["content"] = "AMBIGUOUS SOURCE SECOND COPY"
    monkeypatch.setattr(
        "app.services.agent.steps.finalizer.create_citation_evidence_service",
        lambda: service,
    )
    llm = _mock_finalizer(monkeypatch)

    state = _finalizer_state(tmp_path, project_id, [first_hit, duplicate_hit], user_id)
    result = await finalizer_node(state)

    assert llm.stream.call_count == 0
    assert "AMBIGUOUS SOURCE FIRST COPY" not in result["final_answer"]
    assert "AMBIGUOUS SOURCE SECOND COPY" not in result["final_answer"]
    assert result["evidence"] == []


@pytest.mark.anyio
async def test_finalizer_refuses_when_no_valid_evidence_remains(tmp_path, monkeypatch):
    service, _, user_id, project_id, _, _, hit = _setup()
    hit["content"] = "INVALID EVIDENCE THAT MUST NOT REACH LLM"
    del hit["metadata"]["chunk_id"]
    validate = MagicMock(side_effect=AssertionError("empty evidence must not query sources"))
    service.validate_evidence_with_content = validate
    monkeypatch.setattr(
        "app.services.agent.steps.finalizer.create_citation_evidence_service",
        lambda: service,
    )
    llm = _mock_finalizer(monkeypatch)

    result = await finalizer_node(
        _finalizer_state(tmp_path, project_id, [hit], user_id)
    )

    assert llm.stream.call_count == 0
    validate.assert_not_called()
    assert result["stop_reason"] == "insufficient_evidence"
    assert "INVALID EVIDENCE THAT MUST NOT REACH LLM" not in result["final_answer"]


@pytest.mark.anyio
async def test_finalizer_keeps_original_numeric_index_for_valid_evidence(
    tmp_path, monkeypatch
):
    service, _, user_id, project_id, _, _, valid_hit = _setup()
    invalid_hit = json.loads(json.dumps(valid_hit))
    invalid_hit["content"] = "INVALID FIRST ITEM"
    del invalid_hit["metadata"]["chunk_id"]
    valid_hit["content"] = "VALID SECOND ITEM"
    monkeypatch.setattr(
        "app.services.agent.steps.finalizer.create_citation_evidence_service",
        lambda: service,
    )
    llm = _mock_finalizer(monkeypatch)

    result = await finalizer_node(
        _finalizer_state(tmp_path, project_id, [invalid_hit, valid_hit], user_id)
    )
    prompt = llm.stream.call_args.args[1][1].content

    assert "INVALID FIRST ITEM" not in prompt
    assert "Authoritative source chunk content." in prompt
    assert "VALID SECOND ITEM" not in prompt
    assert "[2] Source:" in prompt
    assert "[1] Source:" not in prompt
    assert [item.evidence_index for item in result["evidence"]] == [2]


def test_evidence_records_are_request_local():
    service, _, _, project_id, _, _, first_hit = _setup()
    _, _, _, _, _, _, second_hit = _setup()
    first, _ = service.prepare_evidence([first_hit], project_id=str(project_id))
    second, _ = service.prepare_evidence(
        [second_hit],
        project_id=second_hit["metadata"]["project_id"],
    )
    assert first[0].evidence_index == second[0].evidence_index == 1
    assert first[0].evidence_id != second[0].evidence_id


def test_evidence_loader_uses_only_current_run_and_turn_artifacts(tmp_path):
    hit = {"id": "hit", "content": "content", "metadata": {"document_id": "doc"}}
    run_id = str(uuid4())
    old_run_id = str(uuid4())
    old_run_dir = tmp_path / old_run_id
    old_run_dir.mkdir()
    old_path, old_artifact = begin_retrieval_artifact(old_run_dir, old_run_id, 2)
    complete_retrieval_artifact(old_path, old_artifact, [{"id": "old"}])
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    other_turn_path, other_turn_artifact = begin_retrieval_artifact(
        run_dir, run_id, 1
    )
    complete_retrieval_artifact(other_turn_path, other_turn_artifact, [{"id": "old-turn"}])
    final_file = run_dir / "final_results.json"
    final_file.write_text(json.dumps({"evidence": [{"id": "stale"}]}), encoding="utf-8")

    missing = load_turn_evidence(run_dir, run_id, 2)
    assert missing.status == "missing"
    assert missing.hits == []

    current_path, current_artifact = begin_retrieval_artifact(run_dir, run_id, 2)
    complete_retrieval_artifact(current_path, current_artifact, [hit])
    loaded = load_turn_evidence(run_dir, run_id, 2)
    assert loaded.status == "completed"
    assert loaded.hits == [hit]
    assert loaded.retrieval_count == 1

    mismatched_dir = tmp_path / "mismatched"
    mismatched_dir.mkdir()
    wrong_run_path, wrong_run_artifact = begin_retrieval_artifact(
        mismatched_dir, old_run_id, 2
    )
    complete_retrieval_artifact(wrong_run_path, wrong_run_artifact, [hit])
    mismatched = load_turn_evidence(mismatched_dir, run_id, 2)
    assert mismatched.status == "invalid"
    assert mismatched.error_types == ("scope_mismatch",)


def test_evidence_loader_aggregates_multiple_retrievals_deterministically(tmp_path):
    run_id = str(uuid4())
    first = {"id": "first", "metadata": {"document_id": "doc", "chunk_id": "1"}}
    duplicate = {"id": "duplicate", "metadata": {"document_id": "doc", "chunk_id": "1"}}
    second = {"id": "second", "metadata": {"document_id": "doc", "chunk_id": "2"}}
    for hits in ([first, second], [duplicate]):
        path, artifact = begin_retrieval_artifact(tmp_path, run_id, 3)
        complete_retrieval_artifact(path, artifact, list(hits))

    loaded = load_turn_evidence(tmp_path, run_id, 3)
    assert loaded.status == "completed"
    assert loaded.hits == [first, second]
    assert loaded.retrieval_count == 2


def test_evidence_loader_rejects_mismatched_run_and_unsupported_schema(tmp_path):
    run_id = str(uuid4())
    path, artifact = begin_retrieval_artifact(tmp_path, str(uuid4()), 1)
    complete_retrieval_artifact(path, artifact, [{"id": "foreign"}])

    loaded = load_turn_evidence(tmp_path, run_id, 1)
    assert loaded.status == "invalid"
    assert loaded.hits == []
    assert "scope_mismatch" in loaded.error_types

    artifact["schema_version"] = 999
    path.write_text(json.dumps(artifact), encoding="utf-8")
    loaded = load_turn_evidence(tmp_path, str(artifact["run_id"]), 1)
    assert loaded.status == "invalid"
    assert loaded.error_types == ("unsupported_schema",)


@pytest.mark.anyio
async def test_finalizer_ignores_legacy_files_without_graph_selected_evidence(
    tmp_path, monkeypatch
):
    service, _, user_id, project_id, _, _, valid_hit = _setup()
    monkeypatch.setattr(
        "app.services.agent.steps.finalizer.create_citation_evidence_service",
        lambda: service,
    )
    llm = _mock_finalizer(monkeypatch)
    state = _finalizer_state(tmp_path, project_id, [], user_id)
    state_dir = Path(state["state_dir"])
    (state_dir / "final_results.json").write_text(
        json.dumps({"evidence": "not a list"}),
        encoding="utf-8",
    )
    (state_dir / "retrieved_hits_turn_1.json").write_text(
        json.dumps([valid_hit]),
        encoding="utf-8",
    )

    result = await finalizer_node(state)

    assert llm.stream.call_count == 0
    assert "Authoritative source chunk content." not in result["final_answer"]
    assert result["evidence"] == []


@pytest.mark.anyio
async def test_finalizer_can_rewrite_prior_answer_with_revalidated_citations(
    tmp_path, monkeypatch
):
    service, _, user_id, project_id, _, _, prior_hit = _setup()
    monkeypatch.setattr(
        "app.services.agent.steps.finalizer.create_citation_evidence_service",
        lambda: service,
    )
    monkeypatch.setattr(
        "app.services.agent.steps.citation_validator.create_citation_evidence_service",
        lambda: service,
    )
    llm = _mock_finalizer(monkeypatch, response_text="Ba nguyên tắc thiết kế [1].")
    state = _finalizer_state(tmp_path, project_id, [], user_id)
    state.update(
        {
            "directive": "Trả lời lại bằng tiếng Việt",
            "current_turn": 0,
            "selected_evidence_run_id": None,
            "history_reuse_approved": True,
            "history_evidence": [prior_hit],
            "conversation_history": [
                {"role": "user", "content": "What is the main idea?", "citations": []},
                {
                    "role": "assistant",
                    "content": "The answer explains three design principles [1].",
                    "citations": [],
                },
            ],
        }
    )

    result = await finalizer_node(state)
    prompt = llm.stream.call_args.args[1][1].content
    validation = await citation_validator_node(
        {
            **state,
            **result,
            "final_answer": result["final_answer"],
            "evidence": result["evidence"],
            "unverified_claims": None,
        }
    )

    assert "The answer explains three design principles [1]." in prompt
    assert "only when those same markers map to" in llm.stream.call_args.args[1][0].content
    assert "Authoritative source chunk content." in prompt
    assert result["final_answer"] == "Ba nguyên tắc thiết kế [1]."
    assert [record.evidence_index for record in result["evidence"]] == [1]
    assert validation["unverified_claims"] is None
    assert [record.evidence_index for record in validation["validated_evidence"]] == [1]


@pytest.mark.anyio
async def test_finalizer_does_not_send_unauthorized_or_stale_chunk_content_to_llm(
    tmp_path, monkeypatch
):
    service, repos, user_id, project_id, _, chunk, hit = _setup()
    monkeypatch.setattr(
        "app.services.agent.steps.finalizer.create_citation_evidence_service",
        lambda: service,
    )
    llm = _mock_finalizer(monkeypatch)
    state = _finalizer_state(tmp_path, project_id, [hit], user_id)
    repos["projects"].get_project = lambda _id: None

    await finalizer_node(state)
    assert llm.stream.call_count == 0

    repos["projects"].get_project = lambda _id: SimpleNamespace(owner_user_id=user_id)
    chunk.source_digest = "f" * 64
    second_state = _finalizer_state(tmp_path / "second", project_id, [hit], user_id)
    await finalizer_node(second_state)
    assert llm.stream.call_count == 0


def test_live_pdf_digest_page_and_project_owner_validation():
    service, _, user_id, project_id, _, _, raw_hit = _setup()
    records, issues = service.prepare_evidence([raw_hit], project_id=str(project_id))
    assert not issues

    result = service.validate_evidence(
        records,
        user_id=str(user_id),
        project_id=str(project_id),
    )
    assert result[records[0].evidence_id] == CitationValidationStatus.SUPPORTED

    changed_source = _setup()
    changed_service, changed_repos, changed_user, changed_project, document, _, hit = changed_source
    changed_document = SimpleNamespace(**document.__dict__)
    changed_document.file_content = b"changed source bytes"
    changed_repos["documents"].get = lambda _id: changed_document
    stale_records, _ = changed_service.prepare_evidence([hit], project_id=str(changed_project))
    stale_result = changed_service.validate_evidence(
        stale_records,
        user_id=str(changed_user),
        project_id=str(changed_project),
    )
    assert stale_result[stale_records[0].evidence_id] == CitationValidationStatus.SOURCE_CHANGED


def test_missing_chunk_and_unauthorized_project_are_invalid_references():
    service, repos, user_id, project_id, _, _, raw_hit = _setup()
    records, issues = service.prepare_evidence([raw_hit], project_id=str(project_id))
    assert not issues

    repos["document_chunks"].get = lambda _id: None
    missing_chunk = service.validate_evidence(
        records,
        user_id=str(user_id),
        project_id=str(project_id),
    )
    assert missing_chunk[records[0].evidence_id] == CitationValidationStatus.INVALID_REFERENCE

    repos["document_chunks"].get = lambda _id: _setup()[5]
    repos["documents"].get = lambda _id: None
    missing_document = service.validate_evidence(
        records,
        user_id=str(user_id),
        project_id=str(project_id),
    )
    assert missing_document[records[0].evidence_id] == CitationValidationStatus.INVALID_REFERENCE
    repos["documents"].get = lambda _id: _setup()[4]
    repos["projects"].get_project = lambda _id: SimpleNamespace(owner_user_id=uuid4())
    unauthorized = service.validate_evidence(
        records,
        user_id=str(user_id),
        project_id=str(project_id),
    )
    assert unauthorized[records[0].evidence_id] == CitationValidationStatus.INVALID_REFERENCE


def test_page_outside_source_pdf_is_rejected():
    service, repos, user_id, project_id, _, chunk, raw_hit = _setup()
    chunk.page_index = 999
    raw_hit["metadata"]["page_index"] = 999
    raw_hit["metadata"]["page_number"] = 1000
    records, issues = service.prepare_evidence([raw_hit], project_id=str(project_id))
    assert not issues
    result = service.validate_evidence(
        records,
        user_id=str(user_id),
        project_id=str(project_id),
    )
    assert result[records[0].evidence_id] == CitationValidationStatus.INVALID_REFERENCE


@pytest.mark.anyio
async def test_validator_rejects_unknown_index_and_preserves_no_citation_behavior():
    invalid = await citation_validator_node(
        {
            "final_answer": "Claim [9].",
            "evidence": [],
            "evidence_issues": [],
            "citation_retry_counter": 0,
        }
    )
    assert invalid["unverified_claims"] == ["9"]
    assert invalid["citation_validation_results"][0].status == CitationValidationStatus.INVALID_REFERENCE

    no_citation = await citation_validator_node(
        {
            "final_answer": "Ungrounded but otherwise complete answer.",
            "evidence": [],
            "evidence_issues": [],
            "citation_retry_counter": 0,
        }
    )
    assert no_citation["unverified_claims"] is None
    assert no_citation["citation_overall_status"] == CitationValidationStatus.UNSUPPORTED.value


@pytest.mark.anyio
async def test_validator_rejects_valid_but_unrelated_source_excerpt(monkeypatch):
    service, _, user_id, project_id, _, _, raw_hit = _setup()
    monkeypatch.setattr(
        "app.services.agent.steps.citation_validator.create_citation_evidence_service",
        lambda: service,
    )
    verifier = MagicMock()
    verifier.complete = AsyncMock(
        return_value=SimpleNamespace(
            # The strict verifier classifies claim instances, not raw markers.
            content='{"supported_claim_ids": [], "unsupported_claim_ids": ["C0"]}'
        )
    )
    monkeypatch.setattr(
        "app.services.llm.gateway.get_llm_gateway",
        lambda: verifier,
    )
    evidence, _ = service.prepare_evidence([raw_hit], project_id=str(project_id))
    result = await citation_validator_node(
        {
            "task_id": "citation-semantic-check",
            "directive": "Does a tuple stay immutable after creation?",
            "user_id": str(user_id),
            "project_id": str(project_id),
            "final_answer": "A tuple stays immutable [1].",
            "evidence": evidence,
            "selected_evidence": [raw_hit],
            "selected_evidence_run_id": "citation-semantic-check",
            "selected_evidence_turn": 1,
            "current_turn": 1,
            "evidence_reuse_approved": False,
            "history_reuse_approved": False,
            "evidence_issues": [],
            "citation_retry_counter": 0,
        },
        config={},
    )

    assert result["unverified_claims"] == ["1"]
    assert result["citation_validation_results"][0].status == CitationValidationStatus.UNSUPPORTED
    verifier.complete.assert_awaited_once()


@pytest.mark.anyio
async def test_duplicate_citation_identity_is_reported_as_ambiguous():
    service, _, _, project_id, _, _, raw_hit = _setup()
    _, issues = service.prepare_evidence(
        [raw_hit, raw_hit],
        project_id=str(project_id),
    )
    citation_id = issues[0]["evidence_id"]
    result = await citation_validator_node(
        {
            "final_answer": f"Ambiguous source [1] and [cit-{citation_id.removeprefix('cit-')}].",
            "evidence": [],
            "evidence_issues": issues,
            "citation_retry_counter": 0,
        }
    )
    assert [item.status for item in result["citation_validation_results"]] == [
        CitationValidationStatus.AMBIGUOUS_REFERENCE,
        CitationValidationStatus.AMBIGUOUS_REFERENCE,
    ]


@pytest.mark.anyio
async def test_validator_maps_all_statuses_and_does_not_drop_invalid_claim_markers():
    valid = EvidenceRecord(
        evidence_id="cit-" + "a" * 24,
        evidence_index=1,
        document_id=uuid4(),
        chunk_id=uuid4(),
        source_digest="b" * 64,
        page_index=0,
        page_number=1,
        parser_signature="parser",
        preview_url="/api/v1/source-preview/documents/example/pages/0",
    )
    state = {
        "final_answer": "First claim [1]. Another claim [2].",
        "evidence": [valid],
        "evidence_issues": [
            {
                "evidence_index": 2,
                "status": CitationValidationStatus.SOURCE_CHANGED.value,
            }
        ],
        "citation_retry_counter": 0,
    }
    result = await citation_validator_node(state)
    assert [item.status for item in result["citation_validation_results"]] == [
        CitationValidationStatus.INVALID_REFERENCE,
        CitationValidationStatus.SOURCE_CHANGED,
    ]
    assert result["citation_overall_status"] == CitationValidationStatus.SOURCE_CHANGED.value
    assert result["unverified_claims"] == ["1", "2"]
    assert set(status.value for status in CitationValidationStatus) == {
        "SUPPORTED",
        "PARTIALLY_SUPPORTED",
        "UNSUPPORTED",
        "INVALID_REFERENCE",
        "AMBIGUOUS_REFERENCE",
        "SOURCE_CHANGED",
    }


@pytest.mark.anyio
async def test_mixed_valid_and_stale_citations_are_partially_supported(monkeypatch):
    service, _, user_id, project_id, _, _, raw_hit = _setup()
    records, issues = service.prepare_evidence([raw_hit], project_id=str(project_id))
    assert not issues
    monkeypatch.setattr(
        "app.services.agent.steps.citation_validator.create_citation_evidence_service",
        lambda: service,
    )
    result = await citation_validator_node(
        {
            "final_answer": "Supported claim [1]. Stale claim [2].",
            "evidence": records,
            "evidence_issues": [
                {
                    "evidence_index": 2,
                    "status": CitationValidationStatus.SOURCE_CHANGED.value,
                }
            ],
            "user_id": str(user_id),
            "project_id": str(project_id),
            "citation_retry_counter": 0,
        }
    )
    assert [item.status for item in result["citation_validation_results"]] == [
        CitationValidationStatus.SUPPORTED,
        CitationValidationStatus.SOURCE_CHANGED,
    ]
    assert result["citation_overall_status"] == CitationValidationStatus.PARTIALLY_SUPPORTED.value
    assert result["unverified_claims"] == ["2"]
    assert len(result["validated_evidence"]) == 1
