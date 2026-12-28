"""Facade re-exporting session event loading, projection, and shadow comparison."""
from __future__ import annotations

from app.services.chat.event_loader import (
    _archived_events,
    _event_as_dict,
    _event_is_archived_stub,
    _event_payload,
    _event_seq,
    _event_type,
    list_session_events_with_archives,
    load_recent_session_events,
)
from app.services.chat.event_projection import (
    _CHECKPOINT_EVENT_TYPES,
    PROJECTOR_EVENT_TYPES,
    _SYNTHETIC_TOOL_STATUSES,
    _event_fields,
    _event_run_id,
    _projector_args,
    _projector_wire_name,
    _tool_result_text,
    project_event_messages,
    project_messages_from_events,
)
from app.services.chat.event_shadow_compare import (
    _normalize_message,
    compare_projected_messages,
    shadow_compare,
    shadow_compare_projected,
)

__all__ = [
    "PROJECTOR_EVENT_TYPES",
    "_CHECKPOINT_EVENT_TYPES",
    "_SYNTHETIC_TOOL_STATUSES",
    "_archived_events",
    "_event_as_dict",
    "_event_fields",
    "_event_is_archived_stub",
    "_event_payload",
    "_event_run_id",
    "_event_seq",
    "_event_type",
    "_normalize_message",
    "_projector_args",
    "_projector_wire_name",
    "_tool_result_text",
    "compare_projected_messages",
    "list_session_events_with_archives",
    "load_recent_session_events",
    "project_event_messages",
    "project_messages_from_events",
    "shadow_compare",
    "shadow_compare_projected",
]
