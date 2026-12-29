from typing import TypedDict, Annotated, List, Optional, Any
from langchain_core.messages import BaseMessage
import operator
from dataclasses import dataclass
from app.shared.enums import StopReason
from app.schemas.dto.source import CitationValidationResult, EvidenceRecord

@dataclass
class ErrorInfo:
    error_type: Optional[str] = None
    error_message: Optional[str] = None
    node_name: Optional[str] = None
    retry_count: int = 0

class TurnRecord(TypedDict):
    turn_number: int
    generated_code: str
    stdout: str
    stderr: str
    returncode: int
    sdk_calls: int
    state_files: List[str]
    action_summary: str
    outcome_summary: str

class TurnSummary(TypedDict):
    turn: int
    action: str
    outcome: str

class AgentState(TypedDict):
    task_id: str
    directive: str
    user_id: Optional[str]
    project_id: Optional[str]
    domain_context: Optional[str]
    constraints: List[str]

    messages: List[BaseMessage]
    conversation_history: List[dict[str, Any]]
    history_evidence: List[Any]
    history_reuse_approved: bool

    turns: Annotated[List[TurnRecord], operator.add]
    current_turn: int
    max_turns: int

    state_dir: str
    evidence_dir: Optional[str]
    state_files: List[str]
    selected_evidence: List[Any]
    selected_evidence_run_id: Optional[str]
    selected_evidence_turn: Optional[int]
    retrieval_artifact_status: Optional[str]
    retrieval_artifact_error: Optional[str]
    artifact_recovery_count: int
    artifact_recovery_required: bool
    artifact_recovery_attempted: bool
    last_failed_code: Optional[str]
    evidence_reuse_approved: bool
    execution_status: Optional[str]

    turn_summaries: List[TurnSummary]
    last_coverage_summary: Optional[str]
    last_error: Optional[str]

    coverage_score: float
    confidence_score: float
    evidence_count: int
    retrieval_score: float
    low_retrieval_counter: int
    stagnation_counter: int

    results: Optional[List[Any]]
    final_answer: Optional[str]
    evidence: List[EvidenceRecord]
    evidence_issues: List[dict]
    validated_evidence: List[EvidenceRecord]
    citation_validation_results: List[CitationValidationResult]
    citation_overall_status: Optional[str]
    unverified_claims: Optional[List[str]]
    citation_retry_counter: int
    is_complete: bool
    stop_reason: Optional[StopReason]
    error_info: Optional[ErrorInfo]

    total_sdk_calls: int
    total_tokens: int
    cost_usd: float

    _pending_code: Optional[str]

    compute_completed: bool
    compute_turn: int
    compute_stdout: str
    compute_code: str
