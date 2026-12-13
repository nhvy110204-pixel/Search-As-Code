"""Phase 1 contract tests: one resolver precedence for every caller.

``resolve_llm_route`` is used identically by Chat, SaC (graph), Guardrails,
the internal SDK and Ingestion. These tests lock the precedence:

    user_llm_config (BYOK) > legacy user_api_keys["openai"]
      > PLATFORM_API_KEYS > OPENAI_API_KEY > PLATFORM_FALLBACK_ROUTES

and the historical BYOK Anthropic/Google validation behaviour that
``llm_factory`` depends on.
"""
from __future__ import annotations

import hashlib
import os

import pytest

from app.config.settings import settings
from app.core.llm_factory import get_llm_client
from app.services.llm.resolver import resolve_llm_route


@pytest.fixture
def platform(monkeypatch):
    def _set(keys=None, openai_key=None, fallback=None, base_url=None):
        monkeypatch.setattr(settings, "PLATFORM_API_KEYS", list(keys or []))
        monkeypatch.setattr(settings, "OPENAI_API_KEY", openai_key)
        monkeypatch.setattr(settings, "PLATFORM_BASE_URL", base_url)
        monkeypatch.setattr(settings, "PLATFORM_FALLBACK_ROUTES", list(fallback or []))
        monkeypatch.setattr(settings, "CHAT_MODEL_NAME", "gpt-4o-mini")

    _set()
    return _set


# -- precedence --------------------------------------------------------------

def test_byok_wins_over_legacy_and_platform(platform):
    platform(keys=["platform-1"], openai_key="direct-key")
    route = resolve_llm_route(
        user_llm_config={
            "provider": "openai",
            "api_key": "byok-key",
            "base_url": "https://custom.example/v1",
            "model": "byok-model",
        },
        legacy_api_keys={"openai": "legacy-key"},
        model_override="override-model",
    )
    assert route.api_key == "byok-key"
    assert route.base_url == "https://custom.example/v1"
    assert route.model == "byok-model"  # BYOK model beats the override
    assert route.is_platform is False


def test_byok_deepseek_without_base_url_gets_official_endpoint(platform):
    platform()
    route = resolve_llm_route(
        user_llm_config={
            "provider": "deepseek",
            "api_key": "ds-key",
            "base_url": None,
            "model": "deepseek-v4-pro",
        }
    )
    assert route.base_url == "https://api.deepseek.com"

    route = resolve_llm_route(
        user_llm_config={
            "provider": "deepseek",
            "api_key": "ds-key",
            "base_url": "https://proxy.example/v1",
            "model": "deepseek-v4-pro",
        }
    )
    assert route.base_url == "https://proxy.example/v1"


def test_platform_fallback_route_gets_default_base_url(platform):
    platform(fallback=[{"provider": "deepseek", "api_keys": ["ds-1"], "model": "deepseek-chat"}])
    route = resolve_llm_route()
    assert route.base_url == "https://api.deepseek.com"


def test_legacy_openai_key_wins_over_platform(platform):
    platform(keys=["platform-1"], openai_key="direct-key")
    route = resolve_llm_route(
        legacy_api_keys={"openai": "legacy-key"}, model_override="m1"
    )
    assert route.api_key == "legacy-key"
    assert route.model == "m1"
    assert route.is_platform is False


def test_platform_keys_rotate_pool_and_beat_direct_key(platform):
    platform(keys=["platform-1", "platform-2"], openai_key="direct-key")
    route = resolve_llm_route()
    assert route.is_platform is True
    assert route.api_key == "platform-1"
    assert route.api_keys == ("platform-1", "platform-2", "direct-key")


def test_direct_openai_key_is_platform_fallback(platform):
    platform(openai_key="direct-key")
    route = resolve_llm_route(model_override="m2")
    assert route.api_key == "direct-key"
    assert route.model == "m2"
    assert route.is_platform is True


def test_platform_fallback_routes_are_last_resort(platform):
    platform(
        fallback=[
            {"provider": "deepseek", "base_url": "https://ds.example/v1",
             "api_keys": ["ds-1"], "model": "deepseek-chat"},
            {"provider": "openai", "api_key": "fb-1", "model": "gpt-4o"},
        ]
    )
    route = resolve_llm_route()
    assert route.provider == "deepseek"
    assert route.api_key == "ds-1"
    assert route.model == "deepseek-chat"
    assert route.is_platform is True
    assert [r.api_key for r in route.fallback_routes] == ["fb-1"]


def test_platform_route_carries_fallback_routes(platform):
    platform(
        keys=["platform-1"],
        fallback=[{"provider": "openai", "api_key": "fb-1"}],
    )
    route = resolve_llm_route()
    assert route.api_key == "platform-1"
    assert [r.api_key for r in route.fallback_routes] == ["fb-1"]


def test_no_key_configured_returns_keyless_route(platform):
    platform()
    route = resolve_llm_route()
    assert route.api_key is None
    assert route.api_keys == ()


def test_resolver_does_not_mutate_environ(platform):
    platform(keys=["platform-1"])
    before = dict(os.environ)
    resolve_llm_route(legacy_api_keys={"openai": "legacy"})
    resolve_llm_route()
    assert dict(os.environ) == before


def test_repr_never_contains_the_key(platform):
    platform(keys=["super-secret-platform-key"])
    route = resolve_llm_route()
    assert "super-secret-platform-key" not in repr(route)
    expected = hashlib.sha256(b"super-secret-platform-key").hexdigest()[:8]
    assert route.key_fingerprint == expected
    assert expected in repr(route.pool_id) or route.pool_id.startswith("platform:")


# -- BYOK providers (llm_factory compatibility) ------------------------------

def test_byok_anthropic_requires_model_and_no_base_url(platform):
    with pytest.raises(ValueError, match="must be selected"):
        resolve_llm_route(
            user_llm_config={"provider": "anthropic", "api_key": "sk-ant-x"}
        )
    with pytest.raises(ValueError, match="does not accept a custom base URL"):
        resolve_llm_route(
            user_llm_config={
                "provider": "anthropic",
                "api_key": "sk-ant-x",
                "model": "claude-sonnet",
                "base_url": "https://example.invalid",
            }
        )
    route = resolve_llm_route(
        user_llm_config={
            "provider": "anthropic",
            "api_key": "sk-ant-x",
            "model": "claude-sonnet",
        }
    )
    assert route.provider == "anthropic"
    assert route.model == "claude-sonnet"


def test_byok_google_aliases_normalize(platform):
    for alias in ("google", "google_genai", "gemini"):
        route = resolve_llm_route(
            user_llm_config={
                "provider": alias,
                "api_key": "google-key",
                "model": "gemini-2.0-flash",
            }
        )
        assert route.provider == "google"


def test_byok_unsupported_provider_raises(platform):
    with pytest.raises(ValueError, match="Unsupported BYOK provider"):
        resolve_llm_route(
            user_llm_config={"provider": "cohere", "api_key": "k", "model": "m"}
        )


def test_openai_compat_alias_normalizes_to_openai(platform):
    route = resolve_llm_route(
        user_llm_config={
            "provider": "openai_compat",
            "api_key": "k",
            "base_url": "http://localhost:11434/v1",
            "model": "llama3",
        }
    )
    assert route.provider == "openai"
    assert route.is_openai_compat is True


def test_user_config_without_key_falls_through_to_platform(platform):
    platform(keys=["platform-1"])
    route = resolve_llm_route(
        user_llm_config={"provider": "anthropic", "model": "claude-sonnet"}
    )
    assert route.api_key == "platform-1"
    assert route.is_platform is True


# -- one precedence for every caller shape -----------------------------------

@pytest.mark.parametrize(
    "make_args",
    [
        # Chat / SaC: resolved personal config + decrypted legacy keys
        lambda: (
            {"provider": "openai", "api_key": "shared-byok", "model": "m"},
            {"openai": "legacy"},
        ),
        # Guardrails / Ingestion: platform only
        lambda: (None, {}),
        # Internal SDK: legacy keys only
        lambda: (None, {"openai": "legacy-key"}),
    ],
)
def test_all_callers_share_the_same_precedence(platform, make_args):
    platform(keys=["platform-1"])
    personal, legacy = make_args()
    route = resolve_llm_route(user_llm_config=personal, legacy_api_keys=legacy)
    if personal:
        assert route.api_key == "shared-byok"
    elif legacy:
        assert route.api_key == "legacy-key"
    else:
        assert route.api_key == "platform-1"


# -- llm_factory builds standard LangChain models from the route -------------

def test_llm_factory_byok_anthropic_and_google_still_work(platform):
    from langchain_anthropic import ChatAnthropic
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_openai import ChatOpenAI

    anthropic = get_llm_client(
        {
            "configurable": {
                "user_llm_config": {
                    "provider": "anthropic",
                    "api_key": "sk-ant-test123456789",
                    "model": "claude-3-5-sonnet-latest",
                }
            }
        }
    )
    assert isinstance(anthropic, ChatAnthropic)

    google = get_llm_client(
        {
            "configurable": {
                "user_llm_config": {
                    "provider": "google",
                    "api_key": "google-test-key-123456789",
                    "model": "gemini-2.0-flash",
                }
            }
        }
    )
    assert isinstance(google, ChatGoogleGenerativeAI)

    openai = get_llm_client(
        {
            "configurable": {
                "user_llm_config": {
                    "provider": "openai_compat",
                    "api_key": "ollama-key",
                    "base_url": "http://localhost:11434/v1",
                    "model": "llama3",
                }
            }
        }
    )
    assert isinstance(openai, ChatOpenAI)
    assert openai.openai_api_base == "http://localhost:11434/v1"
