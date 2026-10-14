import os
import logging
from typing import Optional, Union
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI
from app.config.settings import settings

logger = logging.getLogger(__name__)

def get_llm_client(
    config: Optional[Union[dict, RunnableConfig]] = None,
    model_name: Optional[str] = None,
    streaming: bool = True
) -> ChatOpenAI:
    """
    Factory to resolve the LLM client:
    1. User's personal API key (BYOK) if available.
    2. Direct OpenAI provider if OPENAI_API_KEY is configured in settings/.env.
    3. Shared LiteLLM Proxy if configured and OPENAI_API_KEY is not directly provided.
    """
    user_api_keys = {}
    if config:
        configurable = config.get("configurable", config)
        if isinstance(configurable, dict):
            user_api_keys = configurable.get("user_api_keys") or {}

    model = model_name or settings.CHAT_MODEL_NAME

    # 1. BYOK Path: User has configured their own key
    if "openai" in user_api_keys and user_api_keys["openai"]:
        logger.info("Using user personal API Key (BYOK) for model %s", model)
        return ChatOpenAI(
            api_key=user_api_keys["openai"],
            model=model,
            temperature=0.0,
            streaming=streaming
        )

    # 2. Direct OpenAI Key Path (Primary Platform Provider)
    direct_openai_key = settings.OPENAI_API_KEY or os.environ.get("OPENAI_API_KEY")
    if direct_openai_key and direct_openai_key.startswith("sk-"):
        logger.info("Using platform direct OpenAI API key for model %s", model)
        return ChatOpenAI(
            api_key=direct_openai_key,
            model=model,
            temperature=0.0,
            streaming=streaming
        )

    # 3. Proxy Path: Use platform LiteLLM Proxy if configured
    if settings.LITELLM_PROXY_URL and settings.LITELLM_PROXY_KEY:
        logger.info("Using platform LiteLLM Proxy at %s for model %s", settings.LITELLM_PROXY_URL, model)
        return ChatOpenAI(
            api_key=settings.LITELLM_PROXY_KEY,
            base_url=settings.LITELLM_PROXY_URL,
            model=model,
            temperature=0.0,
            streaming=streaming
        )

    return ChatOpenAI(
        api_key=direct_openai_key or "mock-key",
        model=model,
        temperature=0.0,
        streaming=streaming
    )
