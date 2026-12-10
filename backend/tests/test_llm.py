"""Tests for building chat models and for calling them with fallbacks. No test calls an LLM."""

import time
from datetime import timedelta
from typing import Any

import pytest
from google.api_core.exceptions import ResourceExhausted
from google.rpc.error_details_pb2 import RetryInfo
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openrouter import ChatOpenRouter
from loguru import logger
from pydantic import BaseModel, Field

from yt2blog.config import Settings
from yt2blog.services.llm import (
    CallLimits,
    build_chat_models,
    with_required_tools,
    with_structured_output,
)

GEMINI_TEST_KEY = "test-gemini-key"
OPENROUTER_TEST_KEY = "test-openrouter-key"
LIMITS = CallLimits(timeout_seconds=5.0, max_retries=2)


def make_settings(**overrides: Any) -> Settings:
    """Settings with fake keys and a configured fallback, ignoring the real .env file."""
    values: dict[str, Any] = {
        "llm_provider": "google_genai",
        "llm_model": "gemini-test-model",
        "llm_fallback_provider": "openrouter",
        "llm_fallback_model": "openrouter/test-model",
        "llm_timeout_seconds": 30.0,
        "llm_max_retries": 3,
        "gemini_api_key": GEMINI_TEST_KEY,
        "tavily_api_key": "test-tavily-key",
        "openrouter_api_key": OPENROUTER_TEST_KEY,
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


# Building models from settings (real integration classes, created without any network call)


def test_builds_primary_then_fallback_with_their_keys() -> None:
    """Each provider gets its own model name and its own key from settings, primary first."""
    primary, fallback = build_chat_models(make_settings())

    assert isinstance(primary, ChatGoogleGenerativeAI)
    assert primary.model == "models/gemini-test-model"
    assert primary.google_api_key is not None
    assert primary.google_api_key.get_secret_value() == GEMINI_TEST_KEY

    assert isinstance(fallback, ChatOpenRouter)
    assert fallback.model_name == "openrouter/test-model"
    assert fallback.openrouter_api_key is not None
    assert fallback.openrouter_api_key.get_secret_value() == OPENROUTER_TEST_KEY


def test_each_provider_receives_the_timeout_in_its_own_unit() -> None:
    """The same 30-second setting reaches Gemini as seconds and OpenRouter as milliseconds."""
    primary, fallback = build_chat_models(make_settings(llm_timeout_seconds=30.0))

    assert isinstance(primary, ChatGoogleGenerativeAI)
    assert isinstance(fallback, ChatOpenRouter)
    assert primary.timeout == 30.0
    assert fallback.request_timeout == 30_000


def test_fractional_timeout_is_rounded_to_whole_milliseconds() -> None:
    """OpenRouter only accepts whole milliseconds, so fractions are rounded instead of crashing."""
    _, fallback = build_chat_models(make_settings(llm_timeout_seconds=2.0006))

    assert isinstance(fallback, ChatOpenRouter)
    assert fallback.request_timeout == 2001


def test_gemini_client_makes_one_attempt_and_openrouter_uses_the_retry_setting() -> None:
    """Gemini's own retries are off because rate limits are retried by our code instead."""
    models = build_chat_models(make_settings(llm_max_retries=3))

    assert all(isinstance(model, ChatGoogleGenerativeAI | ChatOpenRouter) for model in models)
    assert [model.max_retries for model in models] == [1, 3]  # type: ignore[attr-defined]


def test_call_limits_come_from_settings() -> None:
    """The deadline and retry count used for every call are the configured ones."""
    limits = CallLimits.from_settings(make_settings(llm_timeout_seconds=45.0, llm_max_retries=4))

    assert limits == CallLimits(timeout_seconds=45.0, max_retries=4)


def test_without_fallback_only_the_primary_is_built() -> None:
    """With no fallback configured, there is exactly one model."""
    models = build_chat_models(make_settings(llm_fallback_provider=None, llm_fallback_model=None))

    assert len(models) == 1
    assert isinstance(models[0], ChatGoogleGenerativeAI)


# Structured output and fallbacks (fake models)


class Answer(BaseModel):
    """A tiny schema standing in for BlogPlan or BlogDraft."""

    text: str


class FakeChatModel(BaseChatModel):
    """A chat model whose structured output returns preset answers or raises preset errors.

    Each call uses the next outcome in `outcomes`; the last one repeats once they run out.
    """

    outcomes: list[Any]
    delay_seconds: float = 0.0
    # Records every call, every schema it was asked to answer in, and the method requested.
    calls: list[Any] = Field(default_factory=list)
    schemas: list[Any] = Field(default_factory=list)
    methods: list[Any] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "fake"

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> ChatResult:
        raise NotImplementedError("Only structured output is used in these tests.")

    def _answer(self, prompt: LanguageModelInput) -> Any:
        outcome = self.outcomes[min(len(self.calls), len(self.outcomes) - 1)]
        self.calls.append(prompt)
        time.sleep(self.delay_seconds)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def with_structured_output(
        self, schema: dict[str, Any] | type, *, include_raw: bool = False, **kwargs: Any
    ) -> Runnable[LanguageModelInput, dict[str, Any] | BaseModel]:
        self.schemas.append(schema)
        self.methods.append(kwargs.get("method"))
        return RunnableLambda(self._answer)

    def bind_tools(self, tools: Any, *, tool_choice: Any = None, **kwargs: Any) -> Any:
        self.methods.append(tool_choice)
        return RunnableLambda(self._answer)


def rate_limit(wait_seconds: float) -> ResourceExhausted:
    """A Gemini quota error asking the caller to retry after `wait_seconds`."""
    retry_info = RetryInfo()
    retry_info.retry_delay.FromTimedelta(timedelta(seconds=wait_seconds))
    return ResourceExhausted("429 You exceeded your current quota.", details=[retry_info])


def test_structured_output_uses_the_primary_when_it_succeeds() -> None:
    """A working primary answers; the fallback is never asked."""
    primary = FakeChatModel(outcomes=[Answer(text="from primary")])
    fallback = FakeChatModel(outcomes=[Answer(text="from fallback")])

    result = with_structured_output((primary, fallback), Answer, LIMITS).invoke("prompt")

    assert result == Answer(text="from primary")
    assert fallback.calls == []


def test_structured_output_falls_back_when_the_primary_fails() -> None:
    """If the primary raises (outage, invalid output), the fallback answers without a retry."""
    primary = FakeChatModel(outcomes=[RuntimeError("service unavailable")])
    fallback = FakeChatModel(outcomes=[Answer(text="from fallback")])

    result = with_structured_output((primary, fallback), Answer, LIMITS).invoke("prompt")

    assert result == Answer(text="from fallback")
    assert len(primary.calls) == 1


def test_structured_output_raises_when_every_model_fails() -> None:
    """When all models fail, the error surfaces instead of returning nothing."""
    primary = FakeChatModel(outcomes=[RuntimeError("primary down")])
    fallback = FakeChatModel(outcomes=[RuntimeError("fallback down")])

    with pytest.raises(RuntimeError):
        with_structured_output((primary, fallback), Answer, LIMITS).invoke("prompt")


def test_schema_is_bound_to_every_model() -> None:
    """Each model gets the same schema via native JSON output, so every answer has one shape."""
    primary = FakeChatModel(outcomes=[Answer(text="ok")])
    fallback = FakeChatModel(outcomes=[Answer(text="ok")])

    with_structured_output((primary, fallback), Answer, LIMITS)

    assert primary.schemas == [Answer]
    assert fallback.schemas == [Answer]
    assert primary.methods == fallback.methods == ["json_schema"]


def test_single_model_works_without_a_fallback_chain() -> None:
    """One model is used directly."""
    only = FakeChatModel(outcomes=[Answer(text="only")])

    result = with_structured_output((only,), Answer, LIMITS).invoke("prompt")

    assert result == Answer(text="only")


def test_no_models_is_rejected() -> None:
    """An empty model list is a programming error, reported immediately."""
    with pytest.raises(ValueError, match="At least one chat model"):
        with_structured_output((), Answer, LIMITS)


def test_tools_are_required_for_every_model() -> None:
    """Each model must call a tool, so mandatory research can't be skipped by any model."""
    primary = FakeChatModel(outcomes=[Answer(text="ok")])
    fallback = FakeChatModel(outcomes=[Answer(text="ok")])

    with_required_tools((primary, fallback), [], LIMITS)

    assert primary.methods == fallback.methods == ["any"]


# Rate limits, deadlines and failure logs


def test_short_rate_limit_waits_and_retries_the_same_model() -> None:
    """A per-minute limit is waited out, so the primary answers instead of the fallback."""
    primary = FakeChatModel(outcomes=[rate_limit(0.01), Answer(text="from primary")])
    fallback = FakeChatModel(outcomes=[Answer(text="from fallback")])

    result = with_structured_output((primary, fallback), Answer, LIMITS).invoke("prompt")

    assert result == Answer(text="from primary")
    assert len(primary.calls) == 2
    assert fallback.calls == []


def test_long_rate_limit_goes_straight_to_the_fallback() -> None:
    """A daily quota resets in hours, so the fallback answers without waiting."""
    primary = FakeChatModel(outcomes=[rate_limit(3600)])
    fallback = FakeChatModel(outcomes=[Answer(text="from fallback")])

    result = with_structured_output((primary, fallback), Answer, LIMITS).invoke("prompt")

    assert result == Answer(text="from fallback")
    assert len(primary.calls) == 1


def test_rate_limit_retries_stop_at_the_configured_limit() -> None:
    """With 2 retries the primary is tried 3 times in total, then the fallback answers."""
    primary = FakeChatModel(outcomes=[rate_limit(0.01)])
    fallback = FakeChatModel(outcomes=[Answer(text="from fallback")])

    result = with_structured_output((primary, fallback), Answer, LIMITS).invoke("prompt")

    assert result == Answer(text="from fallback")
    assert len(primary.calls) == 3


def test_call_past_its_deadline_falls_back_without_waiting_for_it() -> None:
    """A model that doesn't answer in time is abandoned, and the fallback answers."""
    slow = FakeChatModel(outcomes=[Answer(text="too late")], delay_seconds=2.0)
    fallback = FakeChatModel(outcomes=[Answer(text="from fallback")])
    limits = CallLimits(timeout_seconds=0.1, max_retries=2)

    started = time.monotonic()
    result = with_structured_output((slow, fallback), Answer, limits).invoke("prompt")

    assert result == Answer(text="from fallback")
    assert time.monotonic() - started < 1.0
    # A missed deadline is not retried: the same slow call would likely miss it again.
    assert len(slow.calls) == 1


def test_failed_call_logs_the_error_type_and_first_line() -> None:
    """The log names the real error, not the last line of a multi-line message."""
    primary = FakeChatModel(outcomes=[RuntimeError("model overloaded\nretry later\n]")])
    fallback = FakeChatModel(outcomes=[Answer(text="from fallback")])
    messages: list[str] = []
    sink_id = logger.add(messages.append, format="{message}", level="WARNING")
    try:
        with_structured_output((primary, fallback), Answer, LIMITS).invoke("prompt")
    finally:
        logger.remove(sink_id)

    assert any(
        message.startswith("LLM call failed: FakeChatModel")
        and message.endswith("RuntimeError: model overloaded\n")
        for message in messages
    )
