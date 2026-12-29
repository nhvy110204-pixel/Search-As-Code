import enum

class UserPlan(str, enum.Enum):
    FREE = "free"
    PRO = "pro"
    ENTERPRISE = "enterprise"

class MessageRole(str, enum.Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"

class MessageStatus(str, enum.Enum):
    PENDING = "pending"
    STREAMING = "streaming"
    COMPLETED = "completed"
    FAILED = "failed"

class ChatStreamStatus(str, enum.Enum):
    STARTED = "started"
    STREAMING = "streaming"
    COMPLETED = "completed"
    FAILED = "failed"
    DISCONNECTED = "disconnected"

class DocumentStatus(str, enum.Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    READY = "ready"
    COMPLETED = "completed"
    PARTIALLY_AVAILABLE = "partially_available"
    COMPLETED_WITH_WARNINGS = "completed_with_warnings"
    FAILED = "failed"
    QUARANTINED = "quarantined"

    PARSING = "parsing"
    PARSED = "parsed"
    SUMMARIZING = "summarizing"
    CHUNKING = "chunking"
    DEDUPED = "deduped"
    ENRICHED = "enriched"
    EMBEDDING = "embedding"
    LINKED = "linked"


class StepStatus(str, enum.Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    DONE = "done"
    PARTIAL_SUCCESS = "partial_success"
    FAILED_RETRYABLE = "failed_retryable"
    FAILED_PERMANENT = "failed_permanent"
    FAILED = "failed"
    SKIPPED = "skipped"


class TaskStatus(str, enum.Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class IngestionTaskStatus(str, enum.Enum):
    PENDING = "pending"
    RUNNING = "running"
    CHECKING_CACHE = "checking_cache"
    PARSING = "parsing"
    SUMMARIZING = "summarizing"
    CHUNKING = "chunking"
    DEDUPING = "deduping"
    ENRICHING = "enriching"
    EMBEDDING = "embedding"
    LINKING = "linking"
    SAVING = "saving"
    COMPLETED = "completed"
    PARTIAL_SUCCESS = "partial_success"
    FAILED_RETRYABLE = "failed_retryable"
    FAILED_PERMANENT = "failed_permanent"
    FAILED = "failed"
    CANCELLED = "cancelled"


class FailureType(str, enum.Enum):
    RETRYABLE = "retryable"
    PERMANENT = "permanent"
    QUARANTINE = "quarantine"

class ProjectStatus(str, enum.Enum):
    ACTIVE = "active"
    ARCHIVED = "archived"


class InputSourceType(str, enum.Enum):
    TEXT = "text"
    DOCUMENT = "document"
    PDF = "pdf"
    DOCX = "docx"
    PPTX = "pptx"
    IMAGE = "image"
    AUDIO = "audio"
    VIDEO = "video"
    URL = "url"


class InputStatus(str, enum.Enum):
    UPLOADED = "uploaded"
    PROCESSING = "processing"
    READY = "ready"
    FAILED = "failed"

class MemoryType(str, enum.Enum):
    FACT = "fact"
    SUMMARY = "summary"
    PREFERENCE = "preference"


class MemoryLayer(str, enum.Enum):
    L1_TRACE = "l1_trace"
    L2_PROJECT = "l2_project"
    L3_GLOBAL = "l3_global"


class MemoryOperation(str, enum.Enum):
    ADD = "add"
    UPDATE = "update"
    DELETE = "delete"


class MemorySurface(str, enum.Enum):
    CHAT = "chat"
    DOCUMENT = "document"
    PREFERENCE = "preference"

class StopReason(str, enum.Enum):
    COMPLETED = "completed"

    OUT_OF_SCOPE = "out_of_scope"
    INVALID_INPUT = "invalid_input"
    GIBBERISH = "gibberish"
    USER_CANCELLED = "user_cancelled"

    PROMPT_INJECTION = "prompt_injection"
    SAFETY_VIOLATION = "safety_violation"

    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    EVIDENCE_QUALITY_LOW = "evidence_quality_low"
    LOW_CONFIDENCE = "low_confidence"

    STAGNATED = "stagnated"
    SEARCH_PLAN_FAILED = "search_plan_failed"
    HALLUCINATION_DETECTED = "hallucination_detected"
    CITATION_VALIDATION_FAILED = "citation_validation_failed"

    MAX_TURNS_REACHED = "max_turns_reached"
    BUDGET_EXCEEDED = "budget_exceeded"
    CONTEXT_LENGTH_EXCEEDED = "context_length_exceeded"
    TIMEOUT = "timeout"

    RETRIEVAL_FAILURE = "retrieval_failure"
    REPEATED_TOOL_FAILURES = "repeated_tool_failures"
    INTERNAL_ERROR = "internal_error"


class CitationValidationStatus(str, enum.Enum):
    SUPPORTED = "SUPPORTED"
    PARTIALLY_SUPPORTED = "PARTIALLY_SUPPORTED"
    UNSUPPORTED = "UNSUPPORTED"
    INVALID_REFERENCE = "INVALID_REFERENCE"
    AMBIGUOUS_REFERENCE = "AMBIGUOUS_REFERENCE"
    SOURCE_CHANGED = "SOURCE_CHANGED"
