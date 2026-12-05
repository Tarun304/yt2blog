"""Chat models built from settings: a primary model plus an optional fallback.

Every model is created through LangChain's `init_chat_model`; no provider class is used
directly. This module only translates our settings into each provider's parameter units.
"""

from collections.abc import Sequence
from typing import Any

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langchain_core.tracers.schemas import Run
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


def _model_label(model: BaseChatModel) -> str:
    """Short model name for logs, e.g. "gemini-3.8-flash"."""
    name = getattr(model, "model_name", None) or getattr(model, "model", None)
    return str(name).removeprefix("models/") if name else type(model).__name__


def _seconds(run: Run) -> float:
    """How long a finished run took."""
    return (run.end_time - run.start_time).total_seconds() if run.end_time else 0.0


def _with_attempt_logging(
    runnable: Runnable[LanguageModelInput, Any], label: str, schema_name: str
) -> Runnable[LanguageModelInput, Any]:
    """Log when a model is called, how long it took, and why it failed if it did."""

    def on_start(run: Run) -> None:
        logger.info("LLM call started: {} -> {}", label, schema_name)

    def on_end(run: Run) -> None:
        logger.info("LLM call succeeded: {} in {:.1f}s", label, _seconds(run))

    def on_error(run: Run) -> None:
        # The run's error is a full traceback; its last line names the exception.
        reason = (run.error or "unknown error").strip().splitlines()[-1]
        logger.warning("LLM call failed: {} after {:.1f}s: {}", label, _seconds(run), reason)

    return runnable.with_listeners(on_start=on_start, on_end=on_end, on_error=on_error)


def with_structured_output(
    models: Sequence[BaseChatModel], schema: type[BaseModel]
) -> Runnable[LanguageModelInput, Any]:
    """Make every model answer in `schema`, trying the next model if one fails.

    The schema is bound to each model first, then the results are chained as fallbacks,
    because a fallback chain itself can't be given a structured output schema.
    """
    if not models:
        raise ValueError("At least one chat model is required.")

    # json_schema sends the full Pydantic schema (field order, patterns) through the provider's
    # native JSON output; the default tool-calling method drops some of it.
    primary, *fallbacks = (
        _with_attempt_logging(
            model.with_structured_output(schema, method="json_schema"),
            _model_label(model),
            schema.__name__,
        )
        for model in models
    )
    return primary.with_fallbacks(fallbacks) if fallbacks else primary


def with_required_tools(
    models: Sequence[BaseChatModel], tools: Sequence[BaseTool]
) -> Runnable[LanguageModelInput, Any]:
    """Give every model the tools and require at least one tool call, with fallback.

    The tools are bound to each model first, then chained as fallbacks, for the same reason
    as with_structured_output. "any" forces a tool call; OpenRouter translates it to "required".
    """
    if not models:
        raise ValueError("At least one chat model is required.")

    tool_names = ", ".join(tool.name for tool in tools)
    primary, *fallbacks = (
        _with_attempt_logging(
            model.bind_tools(tools, tool_choice="any"), _model_label(model), tool_names
        )
        for model in models
    )
    return primary.with_fallbacks(fallbacks) if fallbacks else primary
