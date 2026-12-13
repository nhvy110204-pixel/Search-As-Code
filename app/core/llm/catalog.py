"""Static provider/model catalog: the single source for what the UI may offer.

Model ids are the models.dev snapshot vendored in DeepTutor
(deeptutor/services/llm/context_window.py, 2026-09-17) merged with the
models this deployment already routes, current defaults first. Each
entry describes one BYOK provider exactly as the routing layer can
serve it (see ``resolver``): whether a model must be picked and whether
a custom base URL is accepted. ``supports_base_url`` is derived from
``OPENAI_COMPAT_PROVIDERS`` so the catalog cannot drift from routing.

Reasoning effort is a per-model property, not per-provider: the same
provider serves models that reject the parameter outright (``gpt-4o-mini``)
next to models with disjoint level sets (``gpt-5`` vs ``gpt-5.6-sol``,
effort-based vs budget-based Claude, binary-thinking DeepSeek).
``supported_reasoning_efforts`` mirrors the family table DeepTutor keeps
in ``services/model_selection/reasoning.py``; the gateway validates the
requested level against it and drops unsupported values instead of
forwarding a level the provider would reject with a 400.

The OpenAI entry leaves ``default_model`` unset: the service resolves
it from settings (``CHAT_MODEL_NAME``) at read time, so deployment
config — not this table — decides the fallback model.
"""
from __future__ import annotations

from dataclasses import dataclass

from .types import OPENAI_COMPAT_PROVIDERS, normalize_provider


@dataclass(frozen=True)
class ProviderCatalogEntry:
    """One BYOK provider the UI may offer, with its selectable models."""

    id: str
    label: str
    models: tuple[str, ...] = ()
    default_model: str | None = None
    requires_model: bool = False
    api_keys_url: str | None = None
    model_placeholder: str | None = None

    @property
    def supports_base_url(self) -> bool:
        """Custom base URLs only reach providers routed OpenAI-compatibly."""
        return normalize_provider(self.id) in OPENAI_COMPAT_PROVIDERS


def supported_reasoning_efforts(provider_id: str, model: str) -> tuple[str, ...]:
    """Reasoning levels accepted for one model (empty = no effort control).

    Provider adapters do not share one enum: Gemini 3 and 2.5 Pro reject
    ``none``, effort-based Claude families reject budget-style levels, and
    DeepSeek reasoners expose only an on/off thinking switch (``minimal``
    off, ``high`` on). Unknown/non-reasoning models return ``()`` so the
    composer hides the selector instead of offering a level that 400s.
    """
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
)
