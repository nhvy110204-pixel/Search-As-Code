import asyncio
import json
import logging
import re
import uuid
from typing import Any, Optional
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.runnables import RunnableConfig

from app.config.settings import settings
from app.core.database import SessionLocal
from app.services.agent.runtime.db import run_db_task
from app.shared.text_content import sanitize_user_facing_content
from app.models.document import Document
from app.services.agent.steps.agent_state import AgentState
from app.shared.enums import CitationValidationStatus, StopReason
from app.guardrails.alignment import build_proactive_refusal
from app.services.llm.gateway import prepare_gateway_call
from app.services.rag.citation_evidence import create_citation_evidence_service
from app.shared.language import detect_response_language, response_language_instruction

logger = logging.getLogger(__name__)
# _MAX_FINALIZER_EVIDENCE / _MAX_EVIDENCE_PER_PAGE canonical definitions live
# in app/services/agent/steps/finalizer_repairs.py (imported below).


def _read_cached_project_metadata(cache_key: str) -> list[dict[str, Any]] | None:
    """Read the cached project metadata (blocking Redis call, worker thread)."""
    from app.services.core.redis_service import redis_cache_service

    r = redis_cache_service.redis
    if not r:
        return None
    data = r.get(cache_key)
    if data is None:
        return None
    cached_docs = json.loads(data)
    return [dict(doc) for doc in cached_docs]


def _cache_project_metadata(cache_key: str, metadata: list[dict[str, Any]]) -> None:
    """Store the project metadata in Redis (blocking call, worker thread)."""
    from app.services.core.redis_service import redis_cache_service

    r = redis_cache_service.redis
    if r:
        r.setex(cache_key, 3600, json.dumps(metadata))


def _load_project_metadata(session, project_uuid: uuid.UUID) -> list[dict[str, Any]]:
    """Load the project document metadata (blocking query, worker thread)."""
    docs = session.query(Document).filter(
        Document.project_id == project_uuid,
        Document.is_deleted.is_(False)
    ).all()

    cached_metadata = []
    for d in docs:
        status_val = d.status.value if hasattr(d.status, "value") else str(d.status)
        summary_val = d.processing_metadata.get("global_summary") if d.processing_metadata else None
        cached_metadata.append({
            "id": str(d.id),
            "file_name": d.file_name,
            "description": d.description,
            "status": status_val,
            "chunk_count": d.chunk_count,
            "global_summary": summary_val,
            "created_at": d.created_at.isoformat() if d.created_at else None
        })
    return cached_metadata



from app.services.agent.steps.finalizer_repairs import (  # noqa: E402,F401
    _MAX_EVIDENCE_PER_PAGE,
    _MAX_FINALIZER_EVIDENCE,
    _append_grounded_scope_repairs,
    _bounded_evidence_hits,
    _source_has_article_section,
    _strip_empty_numbered_headings,
    _strip_unretrieved_article_section,
)

async def _finalize_compute_answer(
    state: AgentState,
    config: Optional[RunnableConfig],
    project_files: list[str],
    response_language: str,
) -> dict:
    """Answer from a verified sandbox execution instead of retrieved evidence.

    Reached only when the execution validator marked the current turn
    compute-completed: code ran with returncode 0 over input data grounded
    in the directive/history and produced stdout. The citation validator's
    compute bypass re-checks that every number in this answer appears in
    that stdout, so the LLM here may only restate the executed result.
    """
    directive = str(state.get("directive") or "")
    code = str(state.get("compute_code") or "")
    stdout = str(state.get("compute_stdout") or "")
    feedback = state.get("unverified_claims") or []
    try:
        gateway, prepared_call = prepare_gateway_call(
            config, stream=True, caller="agent.finalizer"
        )
        system_prompt = (
            "You are a helpful assistant. The user's question was answered by executing "
            "Python code in a sandbox over input data taken from the question or the "
            "conversation. Answer using ONLY the execution output below. Every number "
            "in your answer must appear verbatim in that output. Do NOT add citation "
            "markers like [1]. Do NOT invent or adjust values. Present the result "
            "clearly and concisely.\n"
            + response_language_instruction(response_language)
        )
        if feedback:
            system_prompt += (
                "\nA previous attempt failed verification for this reason: "
                f"{feedback}. Fix it by using only numbers present in the output."
            )
        human_prompt = (
            f"Question: {directive}\n\n"
            f"Executed code:\n```python\n{code}\n```\n"
            f"Execution output:\n{stdout}"
        )
        response_parts: list[str] = []
        async for chunk in gateway.stream(
            prepared_call,
            [SystemMessage(content=system_prompt), HumanMessage(content=human_prompt)],
        ):
            if chunk.delta_text:
                response_parts.append(chunk.delta_text)
        final_answer = sanitize_user_facing_content("".join(response_parts))
        logger.debug(
            "Finalizer compute draft run_id=%s task_id=%s draft=%s",
            state.get("run_id"),
            state.get("task_id"),
            final_answer[:2000],
        )
        if not final_answer.strip():
            raise ValueError("empty compute answer")
        logger.info("Compute answer generated by finalizer from executed stdout.")
        return {
            "final_answer": final_answer,
            "results": [final_answer],
            "evidence": [],
            "evidence_issues": [],
        }
    except Exception as e:
        logger.error("Failed to generate compute answer in finalizer: %s", e, exc_info=True)
        refusal_msg = build_proactive_refusal(project_files, response_language)
        return {
            "final_answer": refusal_msg,
            "results": [refusal_msg],
            "stop_reason": StopReason.INTERNAL_ERROR,
            "evidence": [],
            "evidence_issues": [],
        }


async def finalizer_node(state: AgentState, config: Optional[RunnableConfig] = None) -> dict:
    """
    Finalizer Node: Generates the final grounded answer with citations,
    handles self-correction loops for invalid citations, or falls back to
    a proactive refusal listing project files if evidence is insufficient or citation fails.
    """
    project_id = state.get("project_id")
    stop_reason = state.get("stop_reason")
    directive = state.get("directive", "")
    response_language = detect_response_language(directive)
    unverified_claims = state.get("unverified_claims")
    
    # 1. Fetch available project files for refusal guidance
    # Phase 0.5: the Redis read/write and the document query are blocking
    # calls - they run in worker threads so the event loop keeps serving
    # other streams while the finalizer waits.
    project_files = []
    if project_id:
        cache_key = f"project:{project_id}:documents_metadata"
        cache_hit = False

        try:
            cached_docs = await asyncio.to_thread(
                _read_cached_project_metadata, cache_key
            )
        except Exception as e:
            logger.warning(f"Failed to check/read project documents metadata cache: {e}")

        if cached_docs is not None:
            project_files = [doc["file_name"] for doc in cached_docs]
            cache_hit = True
            logger.info(f"Cache HIT for project documents metadata: project_id={project_id}, count={len(project_files)}")

        if not cache_hit:
            try:
                cached_metadata = await run_db_task(
                    _load_project_metadata,
                    uuid.UUID(project_id),
                    operation="finalizer.project_metadata",
                    session_factory=SessionLocal,
                )
                project_files = [doc["file_name"] for doc in cached_metadata]
                logger.info(f"Cache MISS for project documents metadata: project_id={project_id}, queried {len(project_files)} from DB")

                # Write to Redis
                await asyncio.to_thread(
                    _cache_project_metadata, cache_key, cached_metadata
                )
                logger.info(f"Cached project documents metadata for project_id={project_id}")
            except Exception as e:
                logger.error("Failed to query/cache project files in finalizer: %s", e)
            
    # 2. Consume only the evidence set selected by the graph for this run.
    run_id = state.get("task_id")
    selected_run_id = state.get("selected_evidence_run_id")
    selected_turn = state.get("selected_evidence_turn")
    current_turn = state.get("current_turn", 0)
    evidence_is_current = (
        selected_run_id == run_id
        and isinstance(state.get("selected_evidence"), list)
        and (
            selected_turn == current_turn
            or state.get("evidence_reuse_approved") is True
        )
    )
    if evidence_is_current:
        evidence_hits = state.get("selected_evidence", [])
    elif state.get("history_reuse_approved") is True:
        evidence_hits = state.get("history_evidence", [])
    else:
        evidence_hits = []
    logger.info(
        "Finalizer evidence selection: is_current=%s selected_count=%s "
        "selected_run_id=%s run_id=%s selected_turn=%s current_turn=%s "
        "evidence_reuse_approved=%s history_reuse_approved=%s stop_reason=%s",
        evidence_is_current,
        len(state.get("selected_evidence") or []),
        selected_run_id,
        run_id,
        selected_turn,
        current_turn,
        state.get("evidence_reuse_approved"),
        state.get("history_reuse_approved"),
        stop_reason,
    )
    evidence_hits = _bounded_evidence_hits(evidence_hits)
    if not evidence_is_current and state.get("selected_evidence"):
        logger.warning("Graph evidence selection is stale or out of scope")

    evidence_service = create_citation_evidence_service()
    evidence_records, evidence_issues = evidence_service.prepare_evidence(
        evidence_hits,
        project_id=project_id,
    )
    if evidence_records:
        # Phase 0.5: validation touches the database, Qdrant and the file
        # system - run it in a worker thread so the event loop is not blocked.
        validation_statuses, source_contents = await asyncio.to_thread(
            evidence_service.validate_evidence_with_content,
            evidence_records,
            user_id=state.get("user_id"),
            project_id=project_id,
        )
    else:
        validation_statuses, source_contents = {}, {}
    verified_records = []
    for evidence in evidence_records:
        status = validation_statuses.get(
            evidence.evidence_id,
            CitationValidationStatus.INVALID_REFERENCE,
        )
        content = source_contents.get(evidence.evidence_id)
        if status == CitationValidationStatus.SUPPORTED and content:
            verified_records.append(evidence)
        else:
            issue_status = (
                CitationValidationStatus.INVALID_REFERENCE
                if status == CitationValidationStatus.SUPPORTED
                else status
            )
            evidence_issues.append(
                {
                    "evidence_index": evidence.evidence_index,
                    "evidence_id": evidence.evidence_id,
                    "status": issue_status.value,
                    "reason": "Evidence source is not current and authorized",
                }
            )
    logger.info(
        "Finalizer evidence validation: prepared=%s verified=%s status_counts=%s",
        len(evidence_records),
        len(verified_records),
        {
            str(status): sum(
                1
                for evidence in evidence_records
                if validation_statuses.get(evidence.evidence_id) == status
            )
            for status in set(validation_statuses.values())
        },
    )
    original_evidence_indexes = {
        evidence.evidence_id: evidence.evidence_index
        for evidence in verified_records
    }
    # Preserve the service-assigned evidence indexes. Recontiguifying here would
    # renumber valid evidence after earlier invalid items and make citation
    # markers ambiguous between the graph prompt and validation records.
    evidence_records = verified_records

    # 2b. Compute completion: no retrieved evidence, but the current turn
    # was verified by the execution validator as a grounded computation.
    # The executed stdout — re-checked number-by-number by the citation
    # validator — is the proof artifact for this answer.
    if (
        not evidence_records
        and stop_reason != StopReason.CITATION_VALIDATION_FAILED
        and state.get("compute_completed")
        and state.get("compute_turn") == state.get("current_turn")
    ):
        return await _finalize_compute_answer(
            state, config, project_files, response_language
        )

    # 3. Check hard refusal conditions. Weak retrieval alone is not evidence.
    if stop_reason == StopReason.CITATION_VALIDATION_FAILED or not evidence_records:
        logger.info(
            "Finalizer triggering proactive refusal",
            extra={
                "stop_reason": str(stop_reason) if stop_reason else None,
                "validated_evidence_count": len(evidence_records),
            },
        )
        refusal_msg = build_proactive_refusal(project_files, response_language)
        return {
            "final_answer": refusal_msg,
            "results": [refusal_msg],
            "stop_reason": stop_reason or StopReason.INSUFFICIENT_EVIDENCE,
            "evidence": evidence_records,
            "evidence_issues": evidence_issues,
        }
        
    # 4. Compile evidence string for LLM
    hits_by_index = {
        index: hit
        for index, hit in enumerate(evidence_hits, 1)
        if isinstance(hit, dict)
    }
    evidence_str = ""
    for evidence in evidence_records:
        original_index = original_evidence_indexes.get(evidence.evidence_id)
        hit = hits_by_index.get(original_index) if original_index is not None else None
        if hit is None:
            logger.warning(
                "Skipping validated evidence missing its original result entry",
                extra={"evidence_id": evidence.evidence_id},
            )
            continue
        title_value = hit.get("title", "Document")
        title = str(title_value).replace("\\", "/").rsplit("/", 1)[-1] or "Document"
        content = source_contents[evidence.evidence_id]
        evidence_str += (
            f"[{evidence.evidence_index}] Source: {title} "
            f"(Page: {evidence.page_number})\nContent: {content}\n\n"
        )
    if not evidence_str:
        logger.warning(
            "Finalizer has no prompt evidence after source-index mapping",
            extra={"validated_evidence_count": len(evidence_records)},
        )
        refusal_msg = build_proactive_refusal(project_files, response_language)
        return {
            "final_answer": refusal_msg,
            "results": [refusal_msg],
            "stop_reason": stop_reason or StopReason.INSUFFICIENT_EVIDENCE,
            "evidence": evidence_records,
            "evidence_issues": evidence_issues,
        }
        
    # Mixed case: retrieved evidence supplied the input data and a verified
    # computation produced the result — expose the artifact to the writer
    # alongside the evidence (numbers from stdout are computed, inputs are
    # cited from the evidence entries above).
    if state.get("compute_completed") and state.get("compute_turn") == state.get("current_turn"):
        evidence_str += (
            "\n[Compute artifact — executed in sandbox]\n"
            f"Code:\n```python\n{state.get('compute_code') or ''}\n```\n"
            f"Output:\n{state.get('compute_stdout') or ''}\n"
        )

    # 5. Generate or correct grounded answer via LLM
    try:
        gateway, prepared_call = prepare_gateway_call(
            config, stream=True, caller="agent.finalizer"
        )
        history_lines = []
        for item in state.get("conversation_history", []) or []:
            if (
                isinstance(item, dict)
                and item.get("role") in {"user", "assistant"}
                and isinstance(item.get("content"), str)
                and item["content"]
            ):
                history_lines.append(f"{item['role'].upper()}: {item['content']}")
        history_context = (
            "Prior conversation (context, not independent evidence):\n"
            + "\n\n".join(history_lines)
            + "\n\n"
            if history_lines
            else ""
        )
        history_instruction = (
            "For a request to translate, rephrase, or simplify the prior assistant answer, "
            "preserve its meaning and existing citation markers only when those same markers map to "
            "the matching source entries below. Do not invent, renumber, or transfer citations to another source. "
            "For factual follow-ups, answer only from the retrieved evidence below.\n"
        )
        evidence_discipline = (
            "Completeness: Before drafting, split every compound question into all separately answerable "
            "facets, including details joined by commas, 'and/or', or semicolons. Answer each facet in the "
            "order asked, even when the answer is that the retrieved text does not specify it. For questions "
            "about a person, steps, a deadline, a specific sanction, a comparison, or a page, address each "
            "one explicitly. Never copy a question as an answer heading, leave a numbered item empty, or "
            "silently omit a requested facet. For comparisons, describe each side separately and cite the "
            "matching excerpt for each side; if one side was not retrieved, say so instead of inferring it. "
            "Evidence discipline: Keep definitions, prohibited conduct, procedures, sanctions, time limits, "
            "and exceptions distinct. Never label prohibited conduct as disciplinary forms or penalties; "
            "name a sanction only when the evidence names that sanction. A list of prohibited conduct does not establish a particular penalty. "
            "When asked whether a procedure is complete, distinguish a list of required topics from actual steps, "
            "responsible people, and deadlines; a heading or blank field does not supply those details. "
            "Do not infer an exception by reversing a rule that does apply. Do not use legal "
            "or general knowledge unless asked. A nearby excerpt does not prove that the document omits a rule: "
            "for a missing detail, say only that the retrieved passages do not specify it, unless the evidence "
            "shows the relevant field is blank or covers the full applicable section. Never attach an unrelated "
            "page citation to a missing-detail statement. If the retrieved evidence cannot establish document-wide "
            "absence, explicitly say that the detail was not found in the retrieved passages and avoid claiming "
            "that the full document omits it. State an article number only when the cited excerpt shows that number "
            "as the heading for the same rule; if an excerpt is a continuation or nearby section, name the page only. "
            "A citation marker such as [2] identifies the evidence entry, never the PDF page number. Copy markers "
            "exactly from the evidence list. Write article numbers as plain text ('Điều 21'), never in brackets; "
            "bracketed numbers are reserved for citation markers. Write page numbers as plain text "
            "(for example, 'trang 13'), never [13]. "
            "Entries can share a page but contain different articles: match each claim to the entry whose excerpt "
            "shows the same article heading and topic, not merely the same page. If a claim names a page, it must "
            "match the Page value of its cited entry. Claims about different article headings need their own matching "
            "citations. "
            "Derived and hypothetical conclusions: when a conclusion is derived from cited premises or is an "
            "explicit hypothetical ('nếu...', 'giả sử...', 'suppose/if ...'), state the premises with their "
            "citations in the same sentence and open with an explicit hypothetical frame; never present a "
            "hypothetical conclusion as a fact stated by the document. When restating or rephrasing a prior "
            "assistant answer, keep the citations that supported the original claim. "
            "For a numbered sub-question, put its answer in one concise sentence. For a multi-item list, either "
            "cite each bullet or put one citation at the end of the complete list; keep all listed items in one block.\n"
        )
        
        # Self-correction check: if unverified_claims exist, we prompt for correction
        if unverified_claims:
            logger.info("Finalizer running in citation self-correction path. Unverified claims: %s", unverified_claims)
            missing_facets = [
                str(item).split(":", 1)[1].strip()
                for item in unverified_claims
                if str(item).startswith("Missing answer facet:")
            ]
            completeness_feedback = (
                "Mandatory unanswered facets from the previous validation: "
                + "; ".join(missing_facets)
                + ". For EACH facet, give a cited answer or state specifically that the retrieved passage "
                "does not provide it. Do not leave headings or numbered items blank.\n"
                if missing_facets
                else ""
            )
            system_prompt = (
                "You are a helpful assistant. You previously generated an answer to the user's question, "
                "but it contained invalid/fabricated citation markers or factual sentences without citations.\n"
                "Your task is to rewrite the answer. Preserve the previous draft's structure: keep each table row "
                "and numbered item on its own line with its numbers unchanged; only replace invalid markers with "
                "correct ones from the evidence list and add the missing citation to rows that lacked one. "
                "Do not merge rows, move numbers between rows, or recompute values while repairing. "
                "Ensure that EVERY factual claim has a valid citation from "
                "the list below (e.g. [1], [2]). Do NOT use or fabricate any other citations. Do NOT cite sources "
                "that do not support the claim. Rewrite the full answer from scratch using the original question "
                "as a checklist. Answer every separately requested detail, including who, steps, deadlines, "
                "sanctions, comparisons, and page numbers where asked. Retain supported parts "
                "with citations and explicitly mark unsupported parts as not specified in the retrieved evidence. "
                "For a numbered or lettered request, mirror every requested label in order and never omit a part. "
                "For a natural-language compound request, split it into atomic facets and address each in order. "
                "Never copy the question as an answer heading or leave an empty numbered item. Do not abstain "
                "from the whole answer when some parts are supported. Use one factual claim per "
                "sentence, put its citation at that sentence's end, and cite only the evidence entry whose excerpt "
                "directly supports it. When a conclusion combines inputs from two excerpts, cite BOTH markers at that sentence's end. "
                "Cite factual introductions and conclusions too; do not let a heading classify a list unless its "
                "citation supports that classification. When the source says 'prohibited acts', call them prohibited "
                "acts, not disciplinary forms or penalties. Remove any claim the sources do not establish. "
                "If a citation is unsupported because its excerpt is for a different article or page, replace it only "
                "with an allowed marker whose excerpt shows the exact article and topic; do not reuse a source merely "
                "because it is on the same PDF page.\n"
                + response_language_instruction(response_language)
                + evidence_discipline
                + history_instruction
            )
            human_prompt = (
                f"{history_context}"
                f"User's Question: {directive}\n\n"
                f"Your previous draft (with invalid citations): {state.get('final_answer')}\n\n"
                f"The following citation markers or factual sentences were detected as invalid/unsupported: {unverified_claims}\n\n"
                f"{completeness_feedback}\n"
                f"Here is the valid Retrieved Evidence you MUST use:\n{evidence_str}"
            )
        else:
            system_prompt = (
                "You are a helpful assistant. Generate a clear answer to the user's question "
                "based ONLY on the provided evidence. Cite sources using markdown format like [1], [2]. "
                "Every factual claim must include a citation. Do not mention or use any other external facts "
                "not found in the evidence. For multi-part questions, answer each part separately. When evidence "
                "supports some parts but not others, provide the supported answers with citations and state which "
                "parts are not specified in the retrieved evidence; do not refuse the whole response. Mirror every "
                "numbered or lettered label from the question in order; never omit a part. For natural-language "
                "compound questions, split every separately asked detail into its own answer, including details "
                "joined by commas, conjunctions, or semicolons. Answer who, steps, deadlines, sanctions, comparisons, "
                "and page-number requests explicitly when present. Never copy a question as an answer heading, "
                "leave an empty numbered item, or silently omit a facet. If the "
                "document shows an unfilled template heading or placeholder, identify it as unfilled and cite that "
                "page. Never infer a missing rule from general knowledge or cite a merely related page. Use one "
                "factual claim per sentence, put the citation at that sentence's end, and cite only the evidence "
                "entry whose excerpt directly supports it. When a conclusion combines inputs from two excerpts "
                "(for example an allowance cap from one article plus days already used from the question), "
                "cite BOTH markers at that sentence's end. Entries can share a page but contain different articles: "
                "match each claim to the entry whose excerpt shows the same article heading and topic, not merely the "
                "same page. If a claim names a page, it must match the Page value of its cited entry. Claims about "
                "different article headings need their own matching citations.\n"
                + response_language_instruction(response_language)
                + evidence_discipline
                + history_instruction
            )
            human_prompt = (
                f"{history_context}"
                f"Question: {directive}\n\n"
                f"Retrieved Evidence:\n{evidence_str}"
            )
        
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=human_prompt)
        ]
        
        response_parts: list[str] = []
        async for chunk in gateway.stream(prepared_call, messages):
            if chunk.delta_text:
                response_parts.append(chunk.delta_text)
        final_answer = sanitize_user_facing_content("".join(response_parts))
        final_answer = _append_grounded_scope_repairs(
            final_answer,
            str(directive or ""),
            evidence_records,
            source_contents,
        )
        logger.debug(
            "Finalizer draft branch=%s run_id=%s task_id=%s draft=%s",
            "repair" if unverified_claims else "generate",
            state.get("run_id"),
            state.get("task_id"),
            final_answer[:2000],
        )

        logger.info("Grounded answer successfully generated by finalizer.")
        return {
            "final_answer": final_answer,
            "results": [final_answer],
            "evidence": evidence_records,
            "evidence_issues": evidence_issues,
        }
        
    except Exception as e:
        logger.error("Failed to generate grounded answer in finalizer: %s", e, exc_info=True)
        refusal_msg = build_proactive_refusal(project_files, response_language)
        return {
            "final_answer": refusal_msg,
            "results": [refusal_msg],
            "stop_reason": StopReason.INTERNAL_ERROR,
            "evidence": evidence_records,
            "evidence_issues": evidence_issues,
        }
