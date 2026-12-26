"""Slice H: user preferences as backend source of truth.

Covers: the ``GET/PUT /users/me/preferences`` shape and round-trip
(direct handler invocation with a fake repository, following the
``test_agent_commands`` pattern), invalid-id rejection (400), the real
repository merge into ``users.metadata_["preferences"]``, the mount
policy (disabled tools leave the model-visible surface but not the
internal pipeline mount), disabled-command resolution in stream
preparation, and the citation-mode precedence ladder
(explicit field > command hint > user preference > settings default).
"""
from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from app.api.controllers.users import (
    get_me_preferences,
    router as users_router,
    update_me_preferences,
)
from app.config.settings import settings
from app.repositories.user import (
    UserRepository,
    merge_user_preferences,
    normalize_user_preferences,
)
from app.schemas.dto.user import UserPreferencesUpdate
from app.services.agent.commands import merge_command_instructions
from app.services.agent.tools.mount import (
    MODEL_CALLABLE,
    ToolMountFlags,
    compose_enabled_tools,
    model_visible_tools,
)
from app.services.chat.stream import _resolve_citation_mode, _resolve_turn_commands
from app.services.user.preferences_service import UserPreferencesService


@pytest.fixture(autouse=True)
def _no_readiness(monkeypatch):
    """Deterministic readiness gates: no web key, no skills present."""
    monkeypatch.setattr(
        "app.services.user.preferences_service.readiness_flags",
        lambda: {"has_web": False, "has_skills": False},
    )


# --------------------------------------------------------------------- fakes
class _FakePreferencesRepo:
    """In-memory stand-in for UserRepository's preference methods."""

    def __init__(self):
        self.stored: dict = {}
        self.user_exists = True

    def get_user_preferences(self, user_id):
        return normalize_user_preferences(self.stored.get("preferences"))

    def update_user_preferences(self, user_id, partial):
        if not self.user_exists:
            return None
        self.stored["preferences"] = merge_user_preferences(
            self.stored.get("preferences"), partial
        )
        return dict(self.stored["preferences"])


def _user(metadata_=None):
    return SimpleNamespace(id=uuid.uuid4(), metadata_=metadata_ or {})


def _service(repo=None):
    return UserPreferencesService(repository=repo or _FakePreferencesRepo())


def _by_id(entries):
    return {entry["id"]: entry for entry in entries}


# ------------------------------------------------------------- GET shape
def test_get_preferences_shape_and_gates():
    payload = get_me_preferences(current_user=_user(), service=_service())

    # Tools: full model-callable catalog, readiness-gated, all enabled.
    assert [t["id"] for t in payload["tools"]] == list(MODEL_CALLABLE)
    tools = _by_id(payload["tools"])
    assert tools["retrieval.fanout"]["available"] is True
    assert tools["retrieval.fanout"]["enabled"] is True
    assert tools["retrieval.fanout"]["unavailable_reason"] is None
    assert tools["retrieval.fanout"]["name"]
    assert tools["retrieval.fanout"]["description"]
    for web_id in ("web.search", "web.fetch"):
        assert tools[web_id]["available"] is False
        assert tools[web_id]["unavailable_reason"] == (
            "Cần cấu hình API key tìm kiếm web"
        )
    for skill_id in ("skill.list", "skill.read"):
        assert tools[skill_id]["available"] is False
        assert tools[skill_id]["unavailable_reason"] == (
            "Chưa có skill nào trong thư mục skills"
        )

    # Commands: available + unavailable (beta) rows, enabled flags set.
    commands = _by_id(payload["commands"])
    assert commands["explain"]["available"] is True
    assert commands["explain"]["enabled"] is True
    assert commands["goal"]["available"] is False
    assert commands["goal"]["enabled"] is False

    # Modes: one row per AgentMode; Tài liệu/Thường/Plan usable,
    # SaC off by default (opt-in via AGENT_MODES_ENABLED), Deep Research beta.
    assert payload["modes"] == [
        {"id": "normal", "label": "Tài liệu", "available": True, "enabled": True},
        {"id": "chat", "label": "Thường", "available": True, "enabled": True},
        {"id": "plan", "label": "Plan", "available": True, "enabled": True},
        {"id": "sac", "label": "SaC", "available": False, "enabled": False},
        {
            "id": "deep_research",
            "label": "Deep Research",
            "available": False,
            "enabled": False,
        },
    ]

    assert payload["citation_mode_default"] is None


def test_get_preferences_readiness_open(monkeypatch):
    monkeypatch.setattr(
        "app.services.user.preferences_service.readiness_flags",
        lambda: {"has_web": True, "has_skills": True},
    )
    payload = get_me_preferences(current_user=_user(), service=_service())
    tools = _by_id(payload["tools"])
    assert tools["web.search"]["available"] is True
    assert tools["web.search"]["unavailable_reason"] is None
    assert tools["skill.list"]["available"] is True


def test_preferences_routes_registered():
    routes = {
        (route.path, frozenset(route.methods or ())) for route in users_router.routes
    }
    assert ("/users/me/preferences", frozenset({"GET"})) in routes
    assert ("/users/me/preferences", frozenset({"PUT"})) in routes


# ------------------------------------------------------------- PUT / GET
def test_put_then_get_round_trip():
    repo = _FakePreferencesRepo()
    service = _service(repo)
    user = _user({"unrelated": "keep-me"})

    updated = update_me_preferences(
        payload=UserPreferencesUpdate(
            disabled_tools=["retrieval.fanout", "web.search"],
            disabled_commands=["table"],
            citation_mode_default="verified",
        ),
        current_user=user,
        service=service,
    )
    tools = _by_id(updated["tools"])
    assert tools["retrieval.fanout"]["enabled"] is False
    assert tools["retrieval.fanout"]["available"] is True
    assert tools["web.search"]["enabled"] is False
    assert _by_id(updated["commands"])["table"]["enabled"] is False
    assert _by_id(updated["commands"])["explain"]["enabled"] is True
    assert updated["citation_mode_default"] == "verified"

    # Simulate the reload: the DB row now carries the stored blob, and a
    # fresh GET (from the loaded user object) reads it back identically.
    user.metadata_ = {"unrelated": "keep-me", **repo.stored}
    reread = get_me_preferences(current_user=user, service=service)
    assert reread == updated
    assert repo.stored["preferences"] == {
        "disabled_tools": ["retrieval.fanout", "web.search"],
        "disabled_commands": ["table"],
        "citation_mode_default": "verified",
    }


def test_put_partial_merge_preserves_other_fields():
    repo = _FakePreferencesRepo()
    service = _service(repo)
    user = _user()

    update_me_preferences(
        payload=UserPreferencesUpdate(disabled_tools=["sandbox.exec"]),
        current_user=user,
        service=service,
    )
    # A later partial update must not wipe the earlier tool toggle, and
    # an explicit null citation clears only the citation default.
    update_me_preferences(
        payload=UserPreferencesUpdate(citation_mode_default="off"),
        current_user=user,
        service=service,
    )
    update_me_preferences(
        payload=UserPreferencesUpdate(citation_mode_default=None),
        current_user=user,
        service=service,
    )
    assert repo.stored["preferences"]["disabled_tools"] == ["sandbox.exec"]
    assert repo.stored["preferences"]["citation_mode_default"] is None


def test_update_dto_partial_semantics():
    assert UserPreferencesUpdate(
        disabled_tools=["sandbox.exec"]
    ).model_dump(exclude_unset=True) == {"disabled_tools": ["sandbox.exec"]}
    assert UserPreferencesUpdate(
        citation_mode_default=None
    ).model_dump(exclude_unset=True) == {"citation_mode_default": None}
    assert UserPreferencesUpdate().model_dump(exclude_unset=True) == {}


def test_put_invalid_ids_rejected_400():
    service = _service()

    with pytest.raises(HTTPException) as excinfo:
        update_me_preferences(
            payload=UserPreferencesUpdate(
                disabled_tools=["retrieval.fanout", "bogus.tool"],
                disabled_commands=["goal", "nope"],
            ),
            current_user=_user(),
            service=service,
        )
    assert excinfo.value.status_code == 400
    detail = excinfo.value.detail
    assert detail["invalid_tools"] == ["bogus.tool"]
    # "goal" is a registered but unavailable command: still invalid here.
    assert detail["invalid_commands"] == ["goal", "nope"]


# ------------------------------------------------- repository merge (real)
class _FakeScalars:
    def __init__(self, value):
        self._value = value

    def first(self):
        return self._value


class _FakeResult:
    def __init__(self, value):
        self._value = value

    def scalars(self):
        return _FakeScalars(self._value)


class _FakeSession:
    def __init__(self, user):
        self._user = user
        self.added = []
        self.flushed = False

    def execute(self, query):
        return _FakeResult(self._user)

    def add(self, obj):
        self.added.append(obj)

    def flush(self):
        self.flushed = True


def test_repository_update_merges_into_metadata_preserving_other_keys():
    user = SimpleNamespace(
        id=uuid.uuid4(),
        metadata_={
            "theme": "dark",
            "preferences": {
                "disabled_tools": ["old.tool"],
                "disabled_commands": [],
                "citation_mode_default": "off",
            },
        },
    )
    session = _FakeSession(user)
    # The fake session ignores the select() BaseRepository.get builds and
    # returns our user, so the real repository code path runs unchanged.
    repo = UserRepository(session)  # type: ignore[arg-type]

    merged = repo.update_user_preferences(
        user.id, {"disabled_commands": ["find"], "citation_mode_default": None}
    )

    assert merged == {
        "disabled_tools": ["old.tool"],
        "disabled_commands": ["find"],
        "citation_mode_default": None,
    }
    # Other metadata_ keys survive; a fresh dict was assigned (JSONB dirty).
    assert user.metadata_["theme"] == "dark"
    assert user.metadata_["preferences"] == merged
    assert session.added == [user] and session.flushed is True

    read_back = repo.get_user_preferences(user.id)
    assert read_back == merged


def test_repository_normalize_fails_closed():
    assert normalize_user_preferences(None) == {
        "disabled_tools": [],
        "disabled_commands": [],
        "citation_mode_default": None,
    }
    assert normalize_user_preferences(
        {"disabled_tools": "nope", "citation_mode_default": "banana"}
    ) == {
        "disabled_tools": [],
        "disabled_commands": [],
        "citation_mode_default": None,
    }


# ---------------------------------------------------------------- mount
def test_model_visible_tools_exclude_disabled_but_compose_unchanged():
    flags = ToolMountFlags(
        tool_calling_enabled=True,
        has_documents=True,
        has_spill=True,
        disabled_tools=frozenset({"retrieval.fanout", "sandbox.exec"}),
    )
    visible = model_visible_tools(flags)
    assert "retrieval.fanout" not in visible
    assert "sandbox.exec" not in visible
    assert "retrieval.query" in visible

    # Internal pipeline mount is untouched by the user toggle: the
    # planner/facet-seed batch path still sees the full composed set.
    composed = compose_enabled_tools(flags)
    assert "retrieval.fanout" in composed
    assert "sandbox.exec" in composed

    # Default flags keep the previous behaviour exactly.
    plain = ToolMountFlags(tool_calling_enabled=True, has_spill=True)
    assert "retrieval.fanout" in model_visible_tools(plain)


# ------------------------------------------------- prepare: disabled command
def test_disabled_command_resolves_to_no_instruction():
    definitions = _resolve_turn_commands(["explain", "table"], ["explain"])
    assert [d.id for d in definitions] == ["table"]

    # Every requested command disabled -> exactly like an unknown id:
    # no formatting instruction reaches the agent initial state.
    definitions = _resolve_turn_commands(["explain"], ["explain"])
    assert definitions == []
    assert merge_command_instructions(definitions) == ""

    # Case-insensitive disable matching, registry order retained.
    definitions = _resolve_turn_commands(["table", "find"], ["FIND"])
    assert [d.id for d in definitions] == ["table"]


# ------------------------------------------------------- citation precedence
def test_citation_precedence_user_default_beats_settings(monkeypatch):
    monkeypatch.setattr(
        "app.services.admin.runtime_config_service.get_runtime_str",
        lambda _key, _default: settings.CITATION_MODE_DEFAULT,
    )
    monkeypatch.setattr(settings, "CITATION_MODE_DEFAULT", "off")
    # User preference wins over the settings default (no field/hint).
    assert _resolve_citation_mode(None, None, user_default="verified") == "verified"
    assert _resolve_citation_mode(None, None, user_default="off") == "off"
    # Absent/invalid user default falls through to settings as before.
    assert _resolve_citation_mode(None, None, user_default=None) == "off"
    assert _resolve_citation_mode(None, None, user_default="banana") == "off"

    monkeypatch.setattr(settings, "CITATION_MODE_DEFAULT", "verified")
    assert _resolve_citation_mode(None, None, user_default="off") == "off"


def test_citation_precedence_explicit_and_command_beat_user_default(monkeypatch):
    monkeypatch.setattr(settings, "CITATION_MODE_DEFAULT", "off")
    # Explicit per-turn field beats the user preference.
    assert _resolve_citation_mode("off", None, user_default="verified") == "off"
    # Command hint (explain -> verified) beats the user preference.
    assert _resolve_citation_mode(None, "explain", user_default="off") == "verified"
    # A hint-less command (table) falls through to the user preference.
    assert _resolve_citation_mode(None, "table", user_default="verified") == "verified"
