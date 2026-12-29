from __future__ import annotations

from dataclasses import dataclass

from .types import OPENAI_COMPAT_PROVIDERS, normalize_provider


@dataclass(frozen=True)
class ProviderCatalogEntry:
    id: str
    label: str
    models: tuple[str, ...] = ()
    default_model: str | None = None
    requires_model: bool = False
    api_keys_url: str | None = None
    model_placeholder: str | None = None

    @property
    def supports_base_url(self) -> bool:
        return normalize_provider(self.id) in OPENAI_COMPAT_PROVIDERS


def supported_reasoning_efforts(provider_id: str, model: str) -> tuple[str, ...]:
    name = (model or "").strip().lower()
    provider = normalize_provider(provider_id)
    if not name:
        return ()
    if provider == "google" or "gemini" in name:
        if "gemini-3" in name or "gemini-2.5-pro" in name:
            return ("minimal", "low", "medium", "high")
        if "gemini-2.5" in name:
            return ("none", "low", "medium", "high")
        return ("low", "medium", "high")
    if provider == "anthropic" or "claude" in name:
        if any(part in name for part in ("opus-4-7", "opus-4-8", "opus-5", "sonnet-5", "fable-5")):
            return ("none", "adaptive")
        if any(part in name for part in ("claude-3-7", "sonnet-4", "opus-4", "haiku-4")):
            return ("none", "low", "medium", "high")
        return ()
    if provider == "deepseek":
        if any(part in name for part in ("deepseek-reasoner", "deepseek-v4-pro")):
            return ("minimal", "high")
        return ()
    if "gpt-5.6-sol" in name:
        return ("none", "low", "medium", "high", "xhigh", "max")
    if "gpt-5" in name or "codex" in name:
        return ("minimal", "low", "medium", "high", "xhigh")
    if any(part in name for part in ("o1", "o3", "o4")):
        return ("low", "medium", "high")
    return ()


def supports_tool_calling(provider_id: str, model: str) -> bool:
    provider = normalize_provider(provider_id)
    name = (model or "").strip().lower()
    if "deepseek-reasoner" in name:
        return False
    if "embedding" in name:
        return False
    if name.startswith("bge-") or "/bge-" in name:
        return False
    if provider in {"anthropic", "google"}:
        return True
    return provider in OPENAI_COMPAT_PROVIDERS


PROVIDER_CATALOG: tuple[ProviderCatalogEntry, ...] = (
    ProviderCatalogEntry(
        id="openai",
        label="OpenAI",
        models=("gpt-4o-mini", "gpt-4o", "gpt-4.1-mini", "gpt-4.1", "gpt-3.5-turbo",
            "gpt-4", "gpt-4-turbo", "gpt-4.1-nano", "gpt-4o-2024-05-13",
            "gpt-4o-2024-08-06", "gpt-4o-2024-11-20", "gpt-5", "gpt-5-mini",
            "gpt-5-nano", "gpt-5-pro", "gpt-5.1", "gpt-5.2", "gpt-5.2-chat-latest",
            "gpt-5.2-pro", "gpt-5.3-chat-latest", "gpt-5.3-codex",
            "gpt-5.3-codex-spark", "gpt-5.4", "gpt-5.4-mini", "gpt-5.4-nano",
            "gpt-5.4-pro", "gpt-5.5", "gpt-5.5-pro", "gpt-5.6", "gpt-5.6-luna",
            "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra", ),
        api_keys_url="https://platform.openai.com/api-keys",
    ),
    ProviderCatalogEntry(
        id="anthropic",
        label="Anthropic",
        models=("claude-3-5-sonnet-latest", "claude-sonnet-4-5",
            "claude-3-7-sonnet-latest", "claude-fable-5", "claude-fable-5-1",
            "claude-haiku-4-5", "claude-haiku-4-5-20251001", "claude-opus-4-5",
            "claude-opus-4-5-20251101", "claude-opus-4-6", "claude-opus-4-7",
            "claude-opus-4-8", "claude-opus-5", "claude-sonnet-4-5-20250929",
            "claude-sonnet-4-6", "claude-sonnet-5", ),
        default_model="claude-3-5-sonnet-latest",
        requires_model=True,
        api_keys_url="https://console.anthropic.com/settings/keys",
    ),
    ProviderCatalogEntry(
        id="google",
        label="Google Gemini",
        models=("gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash",
            "gemini-2.5-computer-use-preview-10-2025", "gemini-2.5-flash-lite",
            "gemini-3-flash-preview", "gemini-3.1-flash-lite",
            "gemini-3.1-flash-lite-preview", "gemini-3.1-pro-preview",
            "gemini-3.1-pro-preview-customtools", "gemini-3.5-flash",
            "gemini-3.5-flash-lite", "gemini-3.6-flash", "gemini-3.7-flash",
            "gemini-3.8-flash", "gemini-flash-latest", "gemini-flash-lite-latest", ),
        default_model="gemini-2.5-flash",
        requires_model=True,
        api_keys_url="https://aistudio.google.com/apikey",
    ),
    ProviderCatalogEntry(
        id="deepseek",
        label="DeepSeek",
        models=("deepseek-chat", "deepseek-reasoner", "deepseek-flash", "deepseek-v4",
            "deepseek-v4-flash", "deepseek-v4-flash-vision-exp", "deepseek-v4-pro", ),
        default_model="deepseek-chat",
        requires_model=True,
        api_keys_url="https://platform.deepseek.com/api_keys",
    ),
    ProviderCatalogEntry(
        id="nvidia",
        label="NVIDIA NIM",
        models=(
            "meta/llama-3.3-70b-instruct",
            "meta/llama-3.1-405b-instruct",
            "meta/llama-3.1-8b-instruct",
            "nvidia/llama-3.1-nemotron-70b-instruct",
            "deepseek-ai/deepseek-r1",
            "qwen/qwen2.5-coder-32b-instruct",
            "mistralai/mistral-large-2-instruct",
        ),
        default_model="meta/llama-3.3-70b-instruct",
        requires_model=True,
        api_keys_url="https://build.nvidia.com/settings/api-keys",
        model_placeholder="meta/llama-3.3-70b-instruct",
    ),
)
