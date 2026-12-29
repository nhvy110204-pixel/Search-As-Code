from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any

from app.config.settings import settings
from app.core.llm.types import (
    LANGCHAIN_BRIDGE_PROVIDERS,
    LLMRouteConfig,
    PROVIDER_DEFAULT_BASE_URLS,
    normalize_provider,
)

logger = logging.getLogger(__name__)


def _platform_keys() -> tuple[str, ...]:
    keys: list[str] = []
    for key in getattr(settings, "PLATFORM_API_KEYS", []) or []:
        if key and str(key) not in keys:
            keys.append(str(key))
    direct = getattr(settings, "OPENAI_API_KEY", None)
    if direct and str(direct) not in keys:
        keys.append(str(direct))
    return tuple(keys)


def _parse_fallback_routes(model: str) -> tuple[LLMRouteConfig, ...]:
    routes: list[LLMRouteConfig] = []
    for entry in getattr(settings, "PLATFORM_FALLBACK_ROUTES", []) or []:
        if not isinstance(entry, dict):
            continue
        keys: list[str] = []
        for key in entry.get("api_keys") or []:
            if key and str(key) not in keys:
                keys.append(str(key))
        single = entry.get("api_key")
        if single and str(single) not in keys:
            keys.append(str(single))
        provider = normalize_provider(str(entry.get("provider") or "openai"))
        routes.append(
            LLMRouteConfig(
                provider=provider,
                model=str(entry.get("model") or model),
                api_key=keys[0] if keys else None,
                base_url=entry.get("base_url") or PROVIDER_DEFAULT_BASE_URLS.get(provider),
                is_platform=True,
                platform_keys=tuple(keys[1:]),
            )
        )
    return tuple(routes)


def _byok_route(personal: dict[str, Any], *, model_override: str | None) -> LLMRouteConfig:
    provider = normalize_provider(str(personal.get("provider") or ""))
    model = str(personal.get("model") or model_override or settings.CHAT_MODEL_NAME)
    if provider in LANGCHAIN_BRIDGE_PROVIDERS:
        if personal.get("base_url"):
            label = "Anthropic" if provider == "anthropic" else "Google"
            raise ValueError(f"{label} BYOK does not accept a custom base URL")
        if not personal.get("model"):
            raise ValueError(
                "An Anthropic model must be selected for this key"
                if provider == "anthropic"
                else "A Google model must be selected for this key"
            )
        return LLMRouteConfig(
            provider=provider,
            model=model,
            api_key=str(personal["api_key"]),
            base_url=None,
            is_platform=False,
        )
    if provider == "openai" or provider in {
        "azure",
        "openrouter",
        "deepseek",
        "nvidia",
        "vllm",
        "ollama",
        "custom",
    }:
        return LLMRouteConfig(
            provider=provider,
            model=model,
            api_key=str(personal["api_key"]),
            base_url=personal.get("base_url") or PROVIDER_DEFAULT_BASE_URLS.get(provider),
            is_platform=False,
        )
    raise ValueError(f"Unsupported BYOK provider: {personal.get('provider') or 'unknown'}")


def resolve_llm_route(
    user_llm_config: dict[str, Any] | None = None,
    legacy_api_keys: dict[str, Any] | None = None,
    model_override: str | None = None,
) -> LLMRouteConfig:
    model = model_override or settings.CHAT_MODEL_NAME

    if user_llm_config and user_llm_config.get("api_key"):
        return _byok_route(user_llm_config, model_override=model_override)

    legacy_openai = (legacy_api_keys or {}).get("openai")
    if legacy_openai:
        logger.info("LLM route: legacy user OpenAI key model=%s", model)
        return LLMRouteConfig(
            provider="openai",
            model=model,
            api_key=str(legacy_openai),
            base_url=None,
            is_platform=False,
        )

    fallback_routes = _parse_fallback_routes(model)

    platform_keys = _platform_keys()
    if platform_keys:
        logger.info(
            "LLM route: platform keys model=%s key_count=%s",
            model,
            len(platform_keys),
        )
        return LLMRouteConfig(
            provider="openai",
            model=model,
            api_key=platform_keys[0],
            base_url=getattr(settings, "PLATFORM_BASE_URL", None) or None,
            is_platform=True,
            platform_keys=platform_keys[1:],
            fallback_routes=fallback_routes,
        )

    if fallback_routes:
        primary, rest = fallback_routes[0], fallback_routes[1:]
        return replace(primary, fallback_routes=rest)

    logger.warning("LLM route: no API key configured (model=%s)", model)
    return LLMRouteConfig(
        provider="openai",
        model=model,
        api_key=None,
        base_url=None,
        is_platform=True,
        fallback_routes=fallback_routes,
    )


__all__ = ["resolve_llm_route"]
