from __future__ import annotations

import logging
import re
from typing import Any

from app.schemas.dto.chat import PreparedChatStream
from app.schemas.dto.source import EvidenceRecord
from app.services.agent.commands import (
    merge_command_citation_mode,
    resolve_command,
    resolve_commands,
)
from app.services.agent.runtime.cancellation import CancellationController
from app.shared.language import detect_response_language

logger = logging.getLogger(__name__)


def _user_turn_preferences(user: Any) -> dict[str, Any]:
    from app.services.user.preferences_service import preferences_from_user

    return preferences_from_user(user)


def _resolve_turn_commands(command_ids, disabled_commands=(), mode_id=None) -> list:
    disabled = {
        str(cid).strip().lower()
        for cid in (disabled_commands or ())
        if isinstance(cid, str) and cid.strip()
    }
    return [
        d
        for d in resolve_commands(command_ids, mode_id)
        if d.id not in disabled
    ]


def _resolve_citation_mode(requested: str | None, command=None, user_default=None) -> str:
    if isinstance(requested, str):
        normalized = requested.strip().lower()
        if normalized in {"off", "verified"}:
            return normalized
    if isinstance(command, (list, tuple)):
        _defs = [c for c in command if not isinstance(c, str)] + resolve_commands(
            [c for c in command if isinstance(c, str)]
        )
        suggestion = merge_command_citation_mode(_defs)
    else:
        definition = resolve_command(command) if isinstance(command, str) else command
        suggestion = getattr(definition, "citation_mode", None)
    if isinstance(suggestion, str):
        normalized = suggestion.strip().lower()
        if normalized in {"off", "verified"}:
            return normalized
    if isinstance(user_default, str):
        normalized = user_default.strip().lower()
        if normalized in {"off", "verified"}:
            return normalized
    from app.services.admin.runtime_config_service import get_runtime_str

    default = get_runtime_str("CITATION_MODE_DEFAULT", "verified")
    return "verified" if default.strip().lower() == "verified" else "off"


def resolve_turn_mode(
    picker_mode: str | None,
    resolved_command_mode: str | None,
    plan_state: Any,
) -> dict[str, Any]:
    state = plan_state if isinstance(plan_state, dict) else {}
    doc = state.get("doc") if isinstance(state.get("doc"), dict) else None
    if state.get("pending_execution") and doc:
        return {
            "effective_mode": "normal",
            "plan_active": False,
            "execution_content": str(doc.get("content") or ""),
            "doc_existing": None,
        }
    if state.get("active"):
        return {
            "effective_mode": "plan",
            "plan_active": True,
            "execution_content": None,
            "doc_existing": doc,
        }
    return {
        "effective_mode": resolved_command_mode or picker_mode,
        "plan_active": False,
        "execution_content": None,
        "doc_existing": doc if resolved_command_mode == "plan" else None,
    }


def scope_gate_applies(
    effective_mode: str | None,
    doc_existing: Any,
    execution_content: str | None,
) -> bool:
    if effective_mode == "chat":
        return True
    return (
        effective_mode == "plan"
        and not doc_existing
        and not execution_content
    )


def _history_evidence_hits(history: list[dict[str, Any]]) -> list[Any]:
    latest_assistant = next(
        (
            item
            for item in reversed(history)
            if isinstance(item, dict)
            and item.get("role") == "assistant"
            and not item.get("_interrupted")
        ),
        None,
    )
    if latest_assistant is None:
        return []
    citations = latest_assistant.get("citations")
    if not isinstance(citations, list):
        return []

    evidence_by_index: dict[int, dict[str, Any]] = {}
    for raw_record in citations:
        try:
            evidence = EvidenceRecord.model_validate(raw_record)
        except (TypeError, ValueError):
            continue
        evidence_by_index[evidence.evidence_index] = {
            "id": evidence.evidence_id,
            "title": "Source document",
            "score": 1.0,
            "content": "",
            "metadata": {
                "document_id": str(evidence.document_id),
                "chunk_id": str(evidence.chunk_id),
                "source_digest": evidence.source_digest,
                "page_index": evidence.page_index,
                "page_number": evidence.page_number,
                "crop": list(evidence.crop) if evidence.crop is not None else None,
                "parser_signature": evidence.parser_signature,
                "asset_type": evidence.asset_type,
                "image_refs": evidence.image_refs,
                "source_schema_version": 1,
            },
        }
    if not evidence_by_index:
        return []
    indexed_hits: list[Any] = [None] * max(evidence_by_index)
    for evidence_index, hit in evidence_by_index.items():
        indexed_hits[evidence_index - 1] = hit
    return indexed_hits


def _meta_prior_evidence(
    history: list[dict[str, Any]], answer: str
) -> list[dict[str, Any]]:
    markers = {int(m) for m in re.findall(r"\[(\d+)\]", answer or "")}
    if not markers:
        return []
    latest_assistant = next(
        (
            item
            for item in reversed(history)
            if isinstance(item, dict)
            and item.get("role") == "assistant"
            and not item.get("_interrupted")
        ),
        None,
    )
    if latest_assistant is None:
        return []
    citations = latest_assistant.get("citations")
    if not isinstance(citations, list):
        return []
    return [
        record
        for record in citations
        if isinstance(record, dict) and record.get("evidence_index") in markers
    ]


def _meta_public_citations(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from app.services.agent.runtime.sse_payloads import public_evidence_citations

    return public_evidence_citations(records)


async def run_meta_answer(
    prepared: PreparedChatStream,
    directive_text: str,
    decrypted_keys: dict[str, Any],
    personal_llm_config: dict[str, Any] | None,
    cancellation: CancellationController,
) -> tuple[str, int, int] | None:
    try:
        from app.core.utils import count_tokens
        from app.services.agent.prompts import load_prompt
        from app.services.chat.followup import build_recent_transcript
        from app.services.llm.gateway import get_llm_gateway
        from app.shared.language import response_language_instruction
        from app.shared.text_content import sanitize_user_facing_content

        transcript = build_recent_transcript(prepared.conversation_history or [])
        if not transcript:
            return None
        system_prompt = (
            load_prompt("history_meta_system.txt")
            + response_language_instruction(detect_response_language(directive_text))
        )
        human_prompt = (
            f"Prior conversation:\n{transcript}\n\n"
            f"Current user request: {directive_text}"
        )
        gateway = get_llm_gateway()
        prepared_call = gateway.prepare_call(
            user_llm_config=personal_llm_config,
            legacy_api_keys=decrypted_keys,
            stream=True,
            reasoning_effort=(personal_llm_config or {}).get("reasoning_effort"),
            caller="chat.history_meta",
        )
        parts: list[str] = []
        usage_in = 0
        usage_out = 0
        async for chunk in gateway.stream(
            prepared_call,
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": human_prompt},
            ],
        ):
            if await cancellation.poll_once():
                return None
            usage = getattr(chunk, "usage", None)
            if isinstance(usage, dict):
                usage_in = max(usage_in, int(usage.get("input_tokens", 0) or 0))
                usage_out = max(usage_out, int(usage.get("output_tokens", 0) or 0))
            text = getattr(chunk, "delta_text", "") or ""
            if text:
                parts.append(str(text))
        answer = sanitize_user_facing_content("".join(parts)).strip()
        if not answer:
            return None
        if not usage_in:
            usage_in = count_tokens(system_prompt + human_prompt)
        if not usage_out:
            usage_out = count_tokens(answer)
        return answer, usage_in, usage_out
    except Exception:
        logger.warning(
            "History meta answer generation failed run_id=%s",
            prepared.run_id,
            exc_info=True,
        )
        return None
