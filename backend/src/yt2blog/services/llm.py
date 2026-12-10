"""Chat models built from settings: a primary model plus an optional fallback.

Every model is created through LangChain's `init_chat_model`; no provider class is used
directly. Each call to a model gets a hard deadline, a retry when the provider asks us to wait,
and a log line saying how it went.
"""

import contextvars
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Any, Self

from google.api_core.exceptions import GoogleAPICallError
from google.rpc.error_details_pb2 import RetryInfo
from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.runnables import Runnable, RunnableConfig, RunnableLambda
from langchain_core.tools import BaseTool
from loguru import logger
from pydantic import BaseModel
from tenacity import RetryCallState, Retrying, retry_if_exception, stop_after_attempt

from yt2blog.config import LLMProvider, Settings

# Longer waits (such as a daily quota resetting in hours) go to the fallback model instead.
MAX_RATE_LIMIT_WAIT_SECONDS = 60.0
# Failure reasons are cut to this length so one log line stays readable.
MAX_REASON_LENGTH = 200


@dataclass(frozen=True)
class CallLimits:
    """How long one model call may take, and how often a rate-limited call is retried."""

    timeout_seconds: float
    max_retries: int

    @classmethod
    def from_settings(cls, settings: Settings) -> Self:
        """The limits configured in settings."""
        return cls(
            timeout_seconds=settings.llm_timeout_seconds, max_retries=settings.llm_max_retries
        )


def _provider_timeout(provider: LLMProvider, seconds: float) -> float:
    """Convert our timeout in seconds to the unit the provider's integration expects.

    init_chat_model passes `timeout` through unchanged: langchain-openrouter reads it as whole
    milliseconds, langchain-google-genai as seconds.
    """
    if provider == "openrouter":
        return round(seconds * 1000)
    return seconds


def _provider_retries(provider: LLMProvider, retries: int) -> int:
    """Retries for the provider's own client.

    The Gemini client retries every error after a short fixed wait, including deadlines and
    daily quotas, so it makes a single attempt and rate limits are retried by `_guard` instead.
    """
    if provider == "google_genai":
        return 1
    return retries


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
        max_retries=_provider_retries(provider, settings.llm_max_retries),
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
    """Short model name for logs, without the provider's "models/" prefix."""
    name = getattr(model, "model_name", None) or getattr(model, "model", None)
    return str(name).removeprefix("models/") if name else type(model).__name__


def _describe_error(exc: BaseException) -> str:
    """The exception type and the first line of its message, e.g. "ResourceExhausted: 429 …"."""
    message = str(exc).strip().split("\n", 1)[0]
    reason = f"{type(exc).__name__}: {message}" if message else type(exc).__name__
    return reason[:MAX_REASON_LENGTH]


def _rate_limit_wait(exc: BaseException | None) -> float | None:
    """Seconds the provider asks us to wait before retrying, if that wait is short enough."""
    if not isinstance(exc, GoogleAPICallError):
        return None
    for detail in exc.details:
        if isinstance(detail, RetryInfo):
            seconds = detail.retry_delay.ToTimedelta().total_seconds()
            return seconds if seconds <= MAX_RATE_LIMIT_WAIT_SECONDS else None
    return None


def _wait_requested(state: RetryCallState) -> float:
    """Tenacity wait strategy: the delay the provider asked for."""
    exc = state.outcome.exception() if state.outcome else None
    return _rate_limit_wait(exc) or 0.0


def _run_with_deadline[T](call: Callable[[], T], seconds: float) -> T:
    """Run `call` in a background thread and stop waiting for it after `seconds`.

    Some clients only time out between received bytes, so a slow response can run far past
    their timeout. A thread can't be stopped, so a call past its deadline is abandoned and
    finishes in the background.
    """
    future: Future[T] = Future()
    # The copied context keeps LangChain tracing and the job ID in logs inside the thread.
    context = contextvars.copy_context()

    def target() -> None:
        try:
            future.set_result(context.run(call))
        except Exception as exc:  # noqa: BLE001 - handed to the waiting thread
            future.set_exception(exc)

    threading.Thread(target=target, name="llm-call", daemon=True).start()
    try:
        return future.result(timeout=seconds)
    except TimeoutError:
        if future.done():
            raise
        raise TimeoutError(f"No response within {seconds:g} seconds.") from None


def _guard(
    runnable: Runnable[LanguageModelInput, Any], label: str, task: str, limits: CallLimits
) -> Runnable[LanguageModelInput, Any]:
    """Call one model with a deadline per attempt, retry rate limits, and log every attempt."""

    def attempt(prompt: LanguageModelInput, config: RunnableConfig) -> Any:
        logger.info("LLM call started: {} -> {}", label, task)
        started = time.monotonic()
        try:
            result = _run_with_deadline(
                lambda: runnable.invoke(prompt, config), limits.timeout_seconds
            )
        except Exception as exc:
            elapsed = time.monotonic() - started
            logger.warning(
                "LLM call failed: {} after {:.1f}s: {}", label, elapsed, _describe_error(exc)
            )
            raise
        logger.info("LLM call succeeded: {} in {:.1f}s", label, time.monotonic() - started)
        return result

    def log_retry(state: RetryCallState) -> None:
        wait = state.next_action.sleep if state.next_action else 0.0
        logger.warning("LLM call rate limited: {}; retrying in {:.1f}s", label, wait)

    def invoke(prompt: LanguageModelInput, config: RunnableConfig) -> Any:
        retrying = Retrying(
            retry=retry_if_exception(lambda exc: _rate_limit_wait(exc) is not None),
            wait=_wait_requested,
            stop=stop_after_attempt(limits.max_retries + 1),
            before_sleep=log_retry,
            reraise=True,
        )
        return retrying(attempt, prompt, config)

    return RunnableLambda(invoke, name=label)


def _with_fallbacks(
    runnables: Sequence[Runnable[LanguageModelInput, Any]],
) -> Runnable[LanguageModelInput, Any]:
    """Try each runnable in order until one succeeds."""
    primary, *fallbacks = runnables
    return primary.with_fallbacks(fallbacks) if fallbacks else primary


def with_structured_output(
    models: Sequence[BaseChatModel], schema: type[BaseModel], limits: CallLimits
) -> Runnable[LanguageModelInput, Any]:
    """Make every model answer in `schema`, trying the next model if one fails.

    The schema is bound to each model first, then the results are chained as fallbacks,
    because a fallback chain itself can't be given a structured output schema.
    """
    if not models:
        raise ValueError("At least one chat model is required.")

    # json_schema sends the full Pydantic schema (field order, patterns) through the provider's
    # native JSON output; the default tool-calling method drops some of it.
    return _with_fallbacks(
        [
            _guard(
                model.with_structured_output(schema, method="json_schema"),
                _model_label(model),
                schema.__name__,
                limits,
            )
            for model in models
        ]
    )


def with_required_tools(
    models: Sequence[BaseChatModel], tools: Sequence[BaseTool], limits: CallLimits
) -> Runnable[LanguageModelInput, Any]:
    """Give every model the tools and require at least one tool call, with fallback.

    The tools are bound to each model first, then chained as fallbacks, for the same reason
    as with_structured_output. "any" forces a tool call; OpenRouter translates it to "required".
    """
    if not models:
        raise ValueError("At least one chat model is required.")

    tool_names = ", ".join(tool.name for tool in tools)
    return _with_fallbacks(
        [
            _guard(
                model.bind_tools(tools, tool_choice="any"), _model_label(model), tool_names, limits
            )
            for model in models
        ]
    )
