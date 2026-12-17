"""LangChain model factory (legacy).

Every production LLM caller now goes through ``LLMGateway`` (chat stream,
agent steps, SDK, direct-RAG). This factory is retained only for the
resolver-parity tests that construct standard LangChain models offline;
do not add new production callers here.

Builds the *standard* ``ChatOpenAI`` / ``ChatAnthropic`` /
``ChatGoogleGenerativeAI`` models from the shared core resolver
(``app.core.llm.resolver``), so every caller (Chat, SaC graph nodes,
guardrails bridge, internal SDK bridge) sees identical precedence:

    user_llm_config (BYOK) > legacy user_api_keys["openai"]
      > platform keys (PLATFORM_API_KEYS / OPENAI_API_KEY)

No custom ``BaseChatModel`` wrapper is introduced; native Anthropic/Google
adapters arrive in Phase 1b. SDK-level retries are disabled
(``max_retries=0``) because retry policy belongs to the gateway.

Key rotation here is deliberately **process-local and I/O-free**: this
factory is sync and is called from async graph nodes on the event loop, so
it must never perform a Redis round trip (Phase 0.5 rule). The shared
Redis-backed rotation with cross-process cooldowns lives on the async
gateway path (``LLMGateway``), which is the path that records 429 strikes.
"""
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

# Process-local round-robin for platform keys (see module docstring: the sync
# factory must stay off Redis entirely).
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
    """Pick the next platform key from the process-local pool (no I/O)."""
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
    """
    Factory to resolve the LLM client:
    1. User's personal API key (BYOK) if available.
    2. Legacy per-user OpenAI key.
    3. Platform keys (PLATFORM_API_KEYS / OPENAI_API_KEY, rotated in-process).
    """
    user_api_keys, personal_config = _extract_config(config)
    route = resolve_llm_route(
        user_llm_config=personal_config,
        legacy_api_keys=user_api_keys,
        model_override=model_name,
    )

    # The level travels inside the BYOK config dict (gateway bridge and the
    # direct-RAG fallback both put it there); validate it against the
    # resolved model here so an unsupported level never reaches the wire.
    requested_effort = (personal_config or {}).get("reasoning_effort") or None
    effort: str | None = None
    if requested_effort in supported_reasoning_efforts(route.provider, route.model):
        effort = requested_effort
    # Constructor kwargs per provider shape; ``effort`` below keeps only the
    # plain ``reasoning_effort=`` form each client itself understands.
    client_kwargs: dict = {}
    model_kwargs: dict = {}
    normalized = normalize_provider(route.provider)
    if effort == "none" and normalized == "google":
        # Gemini 2.5 expresses "thinking off" as a zero budget; its
        # ``reasoning_effort`` enum has no "none".
        client_kwargs["thinking_budget"] = 0
        effort = None
    elif effort == "none" and normalized == "anthropic":
        client_kwargs["thinking"] = {"type": "disabled"}
        effort = None
    elif effort == "adaptive" and normalized == "anthropic":
        client_kwargs["thinking"] = {"type": "adaptive"}
        effort = None
    elif effort == "minimal" and normalized == "deepseek":
        # Binary thinking switch (see the OpenAI-compat adapter mapping).
        model_kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
        effort = None
    elif effort and normalized == "deepseek":
        model_kwargs["extra_body"] = {"thinking": {"type": "enabled"}}

    # Historical offline behaviour: with nothing configured, constructing a
    # model must still succeed (calls are stubbed in tests/dev).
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
