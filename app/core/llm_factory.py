import os
import logging
from typing import Optional, Union
from langchain_core.runnables import RunnableConfig
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI
from app.config.settings import settings

logger = logging.getLogger(__name__)

def get_llm_client(
    config: Optional[Union[dict, RunnableConfig]] = None,
    model_name: Optional[str] = None,
    streaming: bool = True
) -> BaseChatModel:
    """
    Factory to resolve the LLM client:
    1. User's personal API key (BYOK) if available.
    2. Shared LiteLLM Proxy when configured for platform-managed calls.
    3. Direct OpenAI provider as a local-development fallback.
    """
    user_api_keys = {}
    personal_config = None
    if config:
        configurable = config.get("configurable", config)
        if isinstance(configurable, dict):
            user_api_keys = configurable.get("user_api_keys") or {}
            personal_config = configurable.get("user_llm_config")

    model = model_name or settings.CHAT_MODEL_NAME

    # 1. BYOK Path: User has configured their own key
    if personal_config and personal_config.get("api_key"):
        provider = str(personal_config.get("provider") or "").lower()
        user_model = personal_config.get("model") or model
        if provider in {"openai", "openai_compat"}:
            return ChatOpenAI(
                api_key=personal_config["api_key"],
                base_url=personal_config.get("base_url") or None,
                model=user_model,
                temperature=0.0,
                streaming=streaming,
            )
        if provider == "anthropic":
            if personal_config.get("base_url"):
                raise ValueError("Anthropic BYOK does not accept a custom base URL")
            if not personal_config.get("model"):
                raise ValueError("An Anthropic model must be selected for this key")
            from langchain_anthropic import ChatAnthropic
            return ChatAnthropic(
                api_key=personal_config["api_key"], model=user_model,
                temperature=0.0, streaming=streaming,
            )
        if provider in {"google", "google_genai", "gemini"}:
            if personal_config.get("base_url"):
                raise ValueError("Google BYOK does not accept a custom base URL")
            if not personal_config.get("model"):
                raise ValueError("A Google model must be selected for this key")
            from langchain_google_genai import ChatGoogleGenerativeAI
            return ChatGoogleGenerativeAI(
                google_api_key=personal_config["api_key"], model=user_model,
                temperature=0.0, streaming=streaming,
            )
        raise ValueError(f"Unsupported BYOK provider: {provider or 'unknown'}")
    if "openai" in user_api_keys and user_api_keys["openai"]:
        logger.info("Using legacy user OpenAI key for model %s", model)
        return ChatOpenAI(api_key=user_api_keys["openai"], model=model, temperature=0.0, streaming=streaming)

    # 2. Platform-managed provider: prefer the proxy so routing and budgets
    # are centralized whenever it is configured.
    if settings.LITELLM_PROXY_URL and settings.LITELLM_PROXY_KEY:
        logger.info("Using platform LiteLLM Proxy at %s for model %s", settings.LITELLM_PROXY_URL, model)
        return ChatOpenAI(
            api_key=settings.LITELLM_PROXY_KEY,
            base_url=settings.LITELLM_PROXY_URL,
            model=model,
            temperature=0.0,
            streaming=streaming
        )

    # 3. Direct provider is a local-development fallback.
    direct_openai_key = settings.OPENAI_API_KEY or os.environ.get("OPENAI_API_KEY")
    if direct_openai_key and isinstance(direct_openai_key, str) and direct_openai_key.startswith("sk-"):
        logger.info("Using platform direct OpenAI API key for model %s", model)
        return ChatOpenAI(
            api_key=direct_openai_key,
            model=model,
            temperature=0.0,
            streaming=streaming,
        )

    return ChatOpenAI(
        api_key=direct_openai_key or "mock-key",
        model=model,
        temperature=0.0,
        streaming=streaming
    )
