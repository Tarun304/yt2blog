"""Chat models built from settings: a primary model plus an optional fallback.

Every model is created through LangChain's `init_chat_model`; no provider class is used
directly. This module only translates our settings into each provider's parameter units.
"""

from collections.abc import Sequence
from typing import Any

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.runnables import Runnable
from loguru import logger
from pydantic import BaseModel

from yt2blog.config import LLMProvider, Settings


def _provider_timeout(provider: LLMProvider, seconds: float) -> float:
    """Convert our timeout in seconds to the unit the provider's integration expects.

    init_chat_model passes `timeout` through unchanged: langchain-openrouter reads it as whole
    milliseconds, langchain-google-genai as seconds.
    """
    if provider == "openrouter":
        return round(seconds * 1000)
    return seconds


def _build_model(provider: LLMProvider, model: str, settings: Settings) -> BaseChatModel:
    """Create one chat model with our timeout and retry limits."""
    api_key = settings.api_key_for(provider)
    if api_key is None:
        # Settings validation already guarantees a key for every configured provider.
        raise ValueError(f"No API key configured for provider {provider!r}.")

    return init_chat_model(
        model,
        model_provider=provider,
        api_key=api_key.get_secret_value(),
        timeout=_provider_timeout(provider, settings.llm_timeout_seconds),
        max_retries=settings.llm_max_retries,
    )


def build_chat_models(settings: Settings) -> tuple[BaseChatModel, ...]:
    """Return the configured chat models in the order to try them: primary, then fallback."""
    models = [_build_model(settings.llm_provider, settings.llm_model, settings)]
    if settings.llm_fallback_provider and settings.llm_fallback_model:
        models.append(
            _build_model(settings.llm_fallback_provider, settings.llm_fallback_model, settings)
        )

    logger.info(
        "LLM ready: {}:{} (fallback: {})",
        settings.llm_provider,
        settings.llm_model,
        f"{settings.llm_fallback_provider}:{settings.llm_fallback_model}"
        if settings.llm_fallback_provider
        else "none",
    )
    return tuple(models)


def with_structured_output(
    models: Sequence[BaseChatModel], schema: type[BaseModel]
) -> Runnable[LanguageModelInput, Any]:
    """Make every model answer in `schema`, trying the next model if one fails.

    The schema is bound to each model first, then the results are chained as fallbacks,
    because a fallback chain itself can't be given a structured output schema.
    """
    if not models:
        raise ValueError("At least one chat model is required.")

    primary, *fallbacks = (model.with_structured_output(schema) for model in models)
    return primary.with_fallbacks(fallbacks) if fallbacks else primary
