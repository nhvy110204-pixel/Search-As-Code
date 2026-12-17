from app.config.settings import settings
from app.services.llm.catalog_service import LlmCatalogService


def _by_id(providers, provider_id):
    return next(p for p in providers if p.id == provider_id)


def test_catalog_includes_openai_with_settings_default():
    providers = LlmCatalogService().list_providers()
    openai = _by_id(providers, "openai")
    assert openai.default_model == settings.CHAT_MODEL_NAME
    assert openai.models
    assert not openai.requires_model
    assert openai.supports_base_url
    # Provider-level flag now means "some model accepts an effort level".
    assert openai.supports_reasoning_effort


def test_catalog_bridge_providers_require_a_model_without_base_url():
    providers = LlmCatalogService().list_providers()
    for provider_id in ("anthropic", "google"):
        entry = _by_id(providers, provider_id)
        assert entry.requires_model
        assert not entry.supports_base_url
        assert entry.models


def test_catalog_deepseek_requires_own_model_and_supports_effort():
    providers = LlmCatalogService().list_providers()
    deepseek = _by_id(providers, "deepseek")
    assert deepseek.requires_model
    assert deepseek.supports_base_url
    assert deepseek.supports_reasoning_effort
    assert "deepseek-chat" in deepseek.models
    assert "deepseek-reasoner" in deepseek.models


def test_catalog_efforts_are_per_model_not_per_provider():
    providers = LlmCatalogService().list_providers()
    openai = _by_id(providers, "openai").efforts_by_model
    assert "gpt-4o-mini" not in openai
    assert openai["gpt-5"] == ["minimal", "low", "medium", "high", "xhigh"]
    assert openai["gpt-5.6-sol"] == ["none", "low", "medium", "high", "xhigh", "max"]

    anthropic = _by_id(providers, "anthropic").efforts_by_model
    assert "claude-3-5-sonnet-latest" not in anthropic
    assert anthropic["claude-sonnet-4-5"] == ["none", "low", "medium", "high"]
    assert anthropic["claude-opus-4-7"] == ["none", "adaptive"]

    google = _by_id(providers, "google").efforts_by_model
    assert google["gemini-2.5-pro"] == ["minimal", "low", "medium", "high"]
    assert google["gemini-2.5-flash"] == ["none", "low", "medium", "high"]

    deepseek = _by_id(providers, "deepseek").efforts_by_model
    assert "deepseek-chat" not in deepseek
    assert deepseek["deepseek-reasoner"] == ["minimal", "high"]


def test_catalog_has_no_openai_compat_and_full_model_lists():
    providers = LlmCatalogService().list_providers()
    assert all(p.id != "openai_compat" for p in providers)
    assert len(_by_id(providers, "openai").models) >= 30
    assert len(_by_id(providers, "anthropic").models) >= 14
    assert len(_by_id(providers, "google").models) >= 16
    assert "deepseek-reasoner" in _by_id(providers, "deepseek").models


def test_catalog_nvidia_requires_model_and_supports_base_url():
    providers = LlmCatalogService().list_providers()
    nvidia = _by_id(providers, "nvidia")
    assert nvidia.label == "NVIDIA NIM"
    assert nvidia.requires_model
    assert nvidia.supports_base_url
    assert nvidia.default_model == "meta/llama-3.3-70b-instruct"
    assert "meta/llama-3.3-70b-instruct" in nvidia.models
