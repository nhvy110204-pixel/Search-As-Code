"""User preferences service (SPEED_ACCURACY_PLAN slice H).

The backend is the source of truth for the settings tabs: this service
builds the ``GET /users/me/preferences`` payload from the live catalogs
(model-callable tools + readiness gates, the command registry, and the
mode registry) merged with the per-user toggles stored in
``users.metadata_["preferences"]``, and validates/applies partial
updates through :class:`UserRepository`.
"""

from __future__ import annotations

import logging
from typing import Any
from uuid import UUID

from app.config.settings import settings
from app.core.logger import service_boundary
from app.repositories.user import normalize_user_preferences
from app.services.agent.commands import COMMAND_REGISTRY, list_commands
from app.services.agent.modes.contract import AgentMode
from app.services.agent.modes.registry import build_default_mode_registry
from app.services.agent.tools.mount import MODEL_CALLABLE, readiness_flags

logger = logging.getLogger(__name__)

_WEB_UNAVAILABLE_REASON = "Cần cấu hình API key tìm kiếm web"
_SKILL_UNAVAILABLE_REASON = "Chưa có skill nào trong thư mục skills"

_MODE_LABELS = {
    AgentMode.NORMAL.value: "Tài liệu",
    AgentMode.CHAT.value: "Thường",
    AgentMode.PLAN.value: "Plan",
    AgentMode.SAC.value: "SaC",
    AgentMode.DEEP_RESEARCH.value: "Deep Research",
}


class InvalidPreferencesError(ValueError):
    """A preferences update carried ids outside the valid catalogs."""

    def __init__(
        self,
        *,
        invalid_tools: list[str] | None = None,
        invalid_commands: list[str] | None = None,
        invalid_citation_mode: Any = None,
    ) -> None:
        self.invalid_tools = list(invalid_tools or [])
        self.invalid_commands = list(invalid_commands or [])
        self.invalid_citation_mode = invalid_citation_mode
        parts = []
        if self.invalid_tools:
            parts.append(f"invalid disabled_tools: {self.invalid_tools}")
        if self.invalid_commands:
            parts.append(f"invalid disabled_commands: {self.invalid_commands}")
        if invalid_citation_mode is not None:
            parts.append(f"invalid citation_mode_default: {invalid_citation_mode!r}")
        super().__init__("; ".join(parts) or "Invalid preferences")


def preferences_from_metadata(metadata_: Any) -> dict[str, Any]:
    """Normalized preferences out of a ``users.metadata_`` mapping."""
    metadata = metadata_ if isinstance(metadata_, dict) else {}
    return normalize_user_preferences(metadata.get("preferences"))


def preferences_from_user(user: Any) -> dict[str, Any]:
    """Normalized preferences from a loaded user object (no DB read)."""
    return preferences_from_metadata(getattr(user, "metadata_", None))


def _dedupe_stripped(values: Any) -> list[str]:
    if not isinstance(values, (list, tuple)):
        return []
    seen: set[str] = set()
    result: list[str] = []
    for item in values:
        if not isinstance(item, str):
            continue
        cleaned = item.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return result


def validate_preferences_update(partial: dict[str, Any]) -> dict[str, Any]:
    """Validate a partial update and return its normalized form.

    ``disabled_tools`` must be a subset of ``MODEL_CALLABLE``;
    ``disabled_commands`` a subset of the *available* command registry
    ids (canonical ids, case-insensitive input). Raises
    :class:`InvalidPreferencesError` carrying every offending id.
    """
    normalized: dict[str, Any] = {}
    invalid_tools: list[str] = []
    invalid_commands: list[str] = []
    invalid_citation: Any = None

    if "disabled_tools" in partial:
        ids = _dedupe_stripped(partial.get("disabled_tools"))
        valid = set(MODEL_CALLABLE)
        invalid_tools = [i for i in ids if i not in valid]
        normalized["disabled_tools"] = [i for i in ids if i in valid]

    if "disabled_commands" in partial:
        available_ids = {
            definition.id
            for definition in COMMAND_REGISTRY.values()
            if definition.available
        }
        canonical: list[str] = []
        for raw in _dedupe_stripped(partial.get("disabled_commands")):
            lowered = raw.lower()
            if lowered in available_ids:
                canonical.append(lowered)
            else:
                invalid_commands.append(raw)
        normalized["disabled_commands"] = canonical

    if "citation_mode_default" in partial:
        value = partial.get("citation_mode_default")
        if value is None:
            normalized["citation_mode_default"] = None
        elif isinstance(value, str) and value.strip().lower() in {"off", "verified"}:
            normalized["citation_mode_default"] = value.strip().lower()
        else:
            invalid_citation = value

    if invalid_tools or invalid_commands or invalid_citation is not None:
        raise InvalidPreferencesError(
            invalid_tools=invalid_tools,
            invalid_commands=invalid_commands,
            invalid_citation_mode=invalid_citation,
        )
    return normalized


def build_preferences_payload(preferences: dict[str, Any]) -> dict[str, Any]:
    """Full GET/PUT response shape from normalized stored preferences."""
    prefs = normalize_user_preferences(preferences)
    disabled_tools = set(prefs["disabled_tools"])
    disabled_commands = set(prefs["disabled_commands"])

    # Tools: every model-callable, gated by the readiness probes.
    readiness = readiness_flags()
    from app.services.agent.tools.catalog import build_default_registry

    registry = build_default_registry()
    tools: list[dict[str, Any]] = []
    for tool_id in MODEL_CALLABLE:
        definition = registry.get(tool_id)
        if tool_id.startswith("web.") and not readiness.get("has_web"):
            available, reason = False, _WEB_UNAVAILABLE_REASON
        elif tool_id.startswith("skill.") and not readiness.get("has_skills"):
            available, reason = False, _SKILL_UNAVAILABLE_REASON
        else:
            available, reason = True, None
        tools.append(
            {
                "id": tool_id,
                "name": definition.name if definition else tool_id,
                "description": definition.description if definition else "",
                "available": available,
                "enabled": tool_id not in disabled_tools,
                "unavailable_reason": reason,
            }
        )

    # Commands: the whole registry menu (available + beta-unavailable).
    catalog = list_commands()
    commands: list[dict[str, Any]] = []
    for entry in list(catalog.get("commands") or []) + list(catalog.get("unavailable") or []):
        available = bool(entry.get("available"))
        commands.append(
            {
                "id": entry["id"],
                "label": entry.get("label", entry["id"]),
                "detail": entry.get("detail", ""),
                "available": available,
                "enabled": available and entry["id"] not in disabled_commands,
            }
        )

    # Modes: registered/enabled ids available, the rest beta-locked.
    enabled_mode_ids = set(
        build_default_mode_registry(settings.AGENT_MODES_ENABLED).enabled_ids()
    )
    modes: list[dict[str, Any]] = []
    for mode in AgentMode:
        mode_id = str(mode.value)
        available = mode_id in enabled_mode_ids
        modes.append(
            {
                "id": mode_id,
                "label": _MODE_LABELS.get(mode_id, mode_id),
                "available": available,
                "enabled": available,
            }
        )

    return {
        "tools": tools,
        "commands": commands,
        "modes": modes,
        "citation_mode_default": prefs["citation_mode_default"],
    }


class UserPreferencesService:
    """Slice-H preferences: read the merged catalog view, write toggles."""

    def __init__(self, repository, uow=None):
        self.repo = repository
        self.uow = uow

    @service_boundary("Get User Preferences")
    def get_preferences_for_user(self, user) -> dict[str, Any]:
        """Payload from an already-loaded user object (no extra DB read)."""
        return build_preferences_payload(preferences_from_user(user))

    @service_boundary("Get User Preferences")
    def get_preferences(self, user_id: UUID) -> dict[str, Any]:
        return build_preferences_payload(self.repo.get_user_preferences(user_id))

    # No @service_boundary here: it wraps non-ValueError exceptions into
    # RuntimeError, which would hide InvalidPreferencesError (a ValueError
    # subclass) from the controller's 400 mapping.
    def update_preferences(self, user_id: UUID, partial: dict[str, Any]) -> dict[str, Any]:
        """Validate, persist the merge, and return the fresh GET shape."""
        normalized = validate_preferences_update(partial)
        merged = self.repo.update_user_preferences(user_id, normalized)
        if merged is None:
            raise LookupError(f"User {user_id} not found")
        # The session cache can serve a stale transient user (with the old
        # metadata_) for up to its TTL; drop it like UserService.update
        # does so the next turn reads the new preferences. Best-effort.
        try:
            from app.services.core.redis_service import redis_cache_service

            r = redis_cache_service.redis
            if r is not None:
                r.delete(f"user:session:{user_id}")
        except Exception as exc:  # noqa: BLE001 - cache is best-effort
            logger.warning("Failed to invalidate user session cache: %s", exc)
        return build_preferences_payload(merged)


__all__ = [
    "InvalidPreferencesError",
    "UserPreferencesService",
    "build_preferences_payload",
    "preferences_from_metadata",
    "preferences_from_user",
    "validate_preferences_update",
]
