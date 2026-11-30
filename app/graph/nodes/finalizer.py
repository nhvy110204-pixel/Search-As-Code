import json
import logging
import uuid
from typing import Optional
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI

from app.config.settings import settings
from app.core.database import SessionLocal
from app.models.document import Document
from app.graph.state.agent_state import AgentState
from app.shared.enums import CitationValidationStatus, StopReason
from app.guardrails.alignment import build_proactive_refusal
from app.core.llm_factory import get_llm_client
from app.services.rag.citation_evidence import create_citation_evidence_service

logger = logging.getLogger(__name__)

async def finalizer_node(state: AgentState, config: Optional[RunnableConfig] = None) -> dict:
    """
    Finalizer Node: Generates the final grounded answer with citations,
    handles self-correction loops for invalid citations, or falls back to
    a proactive refusal listing project files if evidence is insufficient or citation fails.
    """
    project_id = state.get("project_id")
    stop_reason = state.get("stop_reason")
    directive = state.get("directive", "")
    unverified_claims = state.get("unverified_claims")
    
    # 1. Fetch available project files for refusal guidance
    project_files = []
    if project_id:
        from app.services.core.redis_service import redis_cache_service
        cache_key = f"project:{project_id}:documents_metadata"
        cache_hit = False
        
        try:
            r = redis_cache_service.redis
            if r:
                data = r.get(cache_key)
                if data is not None:
                    cached_docs = json.loads(data)
                    project_files = [doc["file_name"] for doc in cached_docs]
                    cache_hit = True
                    logger.info(f"Cache HIT for project documents metadata: project_id={project_id}, count={len(project_files)}")
        except Exception as e:
            logger.warning(f"Failed to check/read project documents metadata cache: {e}")
            
        if not cache_hit:
            db = SessionLocal()
            try:
                docs = db.query(Document).filter(
                    Document.project_id == uuid.UUID(project_id),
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
                
                project_files = [doc["file_name"] for doc in cached_metadata]
                logger.info(f"Cache MISS for project documents metadata: project_id={project_id}, queried {len(project_files)} from DB")
                
                # Write to Redis
                r = redis_cache_service.redis
                if r:
                    r.setex(cache_key, 3600, json.dumps(cached_metadata))
                    logger.info(f"Cached project documents metadata for project_id={project_id}")
            except Exception as e:
                logger.error("Failed to query/cache project files in finalizer: %s", e)
            finally:
                db.close()
            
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
    if not evidence_is_current and state.get("selected_evidence"):
        logger.warning("Graph evidence selection is stale or out of scope")

    evidence_service = create_citation_evidence_service()
    evidence_records, evidence_issues = evidence_service.prepare_evidence(
        evidence_hits,
        project_id=project_id,
    )
    if evidence_records:
        validation_statuses, source_contents = evidence_service.validate_evidence_with_content(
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
    evidence_records = verified_records

    # 3. Check hard refusal conditions
    if stop_reason == StopReason.CITATION_VALIDATION_FAILED or not evidence_records:
        logger.info(
            "Finalizer triggering proactive refusal",
            extra={
                "stop_reason": str(stop_reason) if stop_reason else None,
                "validated_evidence_count": len(evidence_records),
            },
        )
        refusal_msg = build_proactive_refusal(project_files)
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
        hit = hits_by_index.get(evidence.evidence_index)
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
        refusal_msg = build_proactive_refusal(project_files)
        return {
            "final_answer": refusal_msg,
            "results": [refusal_msg],
            "stop_reason": stop_reason or StopReason.INSUFFICIENT_EVIDENCE,
            "evidence": evidence_records,
            "evidence_issues": evidence_issues,
        }
        
    # 5. Generate or correct grounded answer via LLM
    try:
        llm = get_llm_client(config, streaming=True)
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
        
        # Self-correction check: if unverified_claims exist, we prompt for correction
        if unverified_claims:
            logger.info("Finalizer running in citation self-correction path. Unverified claims: %s", unverified_claims)
            system_prompt = (
                "You are a helpful assistant. You previously generated an answer to the user's question, "
                "but it contained invalid/fabricated citation markers that do NOT match the provided evidence.\n"
                "Your task is to rewrite the answer. Ensure that EVERY factual claim has a valid citation from "
                "the list below (e.g. [1], [2]). Do NOT use or fabricate any other citations. Do NOT cite sources "
                "that do not support the claim.\n"
                + history_instruction
            )
            human_prompt = (
                f"{history_context}"
                f"User's Question: {directive}\n\n"
                f"Your previous draft (with invalid citations): {state.get('final_answer')}\n\n"
                f"The following citation markers were detected as invalid/unsupported: {unverified_claims}\n\n"
                f"Here is the valid Retrieved Evidence you MUST use:\n{evidence_str}"
            )
        else:
            system_prompt = (
                "You are a helpful assistant. Generate a clear answer to the user's question "
                "based ONLY on the provided evidence. Cite sources using markdown format like [1], [2]. "
                "Every factual claim must include a citation. Do not mention or use any other external facts "
                "not found in the evidence.\n"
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
        
        response = await llm.ainvoke(messages)
        final_answer = response.content or ""
        
        logger.info("Grounded answer successfully generated by finalizer.")
        return {
            "final_answer": final_answer,
            "results": [final_answer],
            "evidence": evidence_records,
            "evidence_issues": evidence_issues,
        }
        
    except Exception as e:
        logger.error("Failed to generate grounded answer in finalizer: %s", e, exc_info=True)
        refusal_msg = build_proactive_refusal(project_files)
        return {
            "final_answer": refusal_msg,
            "results": [refusal_msg],
            "stop_reason": StopReason.INTERNAL_ERROR,
            "evidence": evidence_records,
            "evidence_issues": evidence_issues,
        }
