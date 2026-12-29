import logging
from typing import Optional, Union

from langchain_anthropic import ChatAnthropic
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.runnables import RunnableConfig
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

from app.core.llm.catalog import supported_reasoning_efforts
from app.core.llm.key_pool import InMemoryKeyPool
from app.core.llm.resolver import resolve_llm_route
from app.core.llm.types import normalize_provider

logger = logging.getLogger(__name__)


_factory_key_pool = InMemoryKeyPool()


def _extract_config(config) -> tuple[dict, dict | None]:
    user_api_keys: dict = {}
    personal_config = None
    if config:
        configurable = config.get("configurable", config)
        if isinstance(configurable, dict):
            user_api_keys = configurable.get("user_api_keys") or {}
            personal_config = configurable.get("user_llm_config")
    return user_api_keys, personal_config


def _rotate_platform_key(route) -> str:
    keys = route.api_keys
    if len(keys) <= 1:
        return route.api_key or "mock-key"
    key = _factory_key_pool.acquire(route.pool_id, keys)
    return key or route.api_key or "mock-key"


def get_llm_client(
    config: Optional[Union[dict, RunnableConfig]] = None,
    model_name: Optional[str] = None,
    streaming: bool = True
) -> BaseChatModel:
    user_api_keys, personal_config = _extract_config(config)
    route = resolve_llm_route(
        user_llm_config=personal_config,
        legacy_api_keys=user_api_keys,
        model_override=model_name,
    )

    requested_effort = (personal_config or {}).get("reasoning_effort") or None
    effort: str | None = None
    if requested_effort in supported_reasoning_efforts(route.provider, route.model):
        effort = requested_effort

    client_kwargs: dict = {}
    model_kwargs: dict = {}
    normalized = normalize_provider(route.provider)
    if effort == "none" and normalized == "google":
        client_kwargs["thinking_budget"] = 0
        effort = None
    elif effort == "none" and normalized == "anthropic":
        client_kwargs["thinking"] = {"type": "disabled"}
        effort = None
    elif effort == "adaptive" and normalized == "anthropic":
        client_kwargs["thinking"] = {"type": "adaptive"}
        effort = None
    elif effort == "minimal" and normalized == "deepseek":
        model_kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
        effort = None
    elif effort and normalized == "deepseek":
        model_kwargs["extra_body"] = {"thinking": {"type": "enabled"}}

    api_key = route.api_key or "mock-key"
    provider = normalize_provider(route.provider)

    if provider == "anthropic":
        return ChatAnthropic(
            api_key=api_key, model=route.model,
            temperature=0.0, streaming=streaming, max_retries=0,
            reasoning_effort=effort, **client_kwargs,
        )
    if provider == "google":
        return ChatGoogleGenerativeAI(
            google_api_key=api_key, model=route.model,
            temperature=0.0, streaming=streaming,
            reasoning_effort=effort, **client_kwargs,
        )
    if provider in {"openai", "azure", "openrouter", "deepseek", "nvidia", "vllm", "ollama", "custom"}:
        if route.is_platform:
            api_key = _rotate_platform_key(route)
            logger.info(
                "LLM factory: platform route provider=%s model=%s keys=%s",
                provider,
                route.model,
                len(route.api_keys),
            )
        else:
            logger.info(
                "LLM factory: user route provider=%s model=%s", provider, route.model
            )
        return ChatOpenAI(
            api_key=api_key,
            base_url=route.base_url or None,
            model=route.model,
            temperature=0.0,
            streaming=streaming,
            max_retries=0,
            reasoning_effort=effort,
            model_kwargs=model_kwargs,
        )

    raise ValueError(f"Unsupported BYOK provider: {route.provider or 'unknown'}")
