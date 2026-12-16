"""ModeRouter: pure resolution of the per-turn mode selection (§3.6).

Precedence: per-turn choice carried in run state -> session default ->
settings ``AGENT_DEFAULT_MODE``. The result is a frozen ``ModeSnapshot``;
an unknown mode fails closed to NORMAL with a warning log.
"""

from __future__ import annotations

import logging
from typing import Any

from app.config.settings import settings
from app.services.agent.modes.contract import ModeSnapshot
from app.services.agent.modes.registry import ModeRegistry, build_default_mode_registry

logger = logging.getLogger(__name__)


class ModeRouter:
    def __init__(self, registry: ModeRegistry | None = None) -> None:
        self._registry = registry or build_default_mode_registry(
            getattr(settings, "AGENT_MODES_ENABLED", ["normal"])
        )

    @property
    def registry(self) -> ModeRegistry:
        return self._registry

    def resolve(
        self,
        *,
        state_mode: str | None = None,
        session_mode: str | None = None,
        settings_mode: str | None = None,
    ) -> ModeSnapshot:
        chosen: str | None = None
        source = "settings"
        for candidate, label in (
            (state_mode, "state"),
            (session_mode, "session"),
            (settings_mode, "settings"),
        ):
            if candidate and str(candidate).strip():
                chosen = str(candidate).strip().lower()
                source = label
                break
        if chosen is None:
            chosen = str(getattr(settings, "AGENT_DEFAULT_MODE", "normal") or "normal").lower()
            source = "settings"
        definition = self._registry.get(chosen)
        resolved_id = str(definition.id.value if hasattr(definition.id, "value") else definition.id)
        return ModeSnapshot.from_definition(definition, source=source)

    def resolve_requested(self, mode_id: str | None) -> str | None:
        """Canonical id of an explicitly requested mode, or ``None``.

        ``None`` means "no per-turn choice" (the caller keeps the session /
        settings default). An unknown or disabled id is *ignored* with a
        warning instead of silently switching the turn to another mode:
        the registry fails closed to NORMAL only when it must resolve one.
        """
        if mode_id is None:
            return None
        key = str(mode_id).strip().lower()
        if not key:
            return None
        if key not in self._registry:
            logger.warning("Unknown requested agent mode %r; ignoring it", key)
            return None
        definition = self._registry.get(key)
        return str(
            definition.id.value
            if hasattr(definition.id, "value")
            else definition.id
        )

    def resolve_for_state(self, state: dict[str, Any]) -> ModeSnapshot:
        snapshot = state.get("mode_snapshot") if isinstance(state, dict) else None
        if isinstance(snapshot, ModeSnapshot):
            return snapshot
        return self.resolve(
            state_mode=state.get("agent_mode") or state.get("mode"),
            session_mode=state.get("session_mode"),
            settings_mode=getattr(settings, "AGENT_DEFAULT_MODE", "normal"),
        )


__all__ = ["ModeRouter"]
