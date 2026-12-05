"""Tests for building chat models and structured-output fallbacks. No test calls an LLM."""

from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openrouter import ChatOpenRouter
from pydantic import BaseModel, Field

from yt2blog.config import Settings
from yt2blog.services.llm import build_chat_models, with_required_tools, with_structured_output

GEMINI_TEST_KEY = "test-gemini-key"
OPENROUTER_TEST_KEY = "test-openrouter-key"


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


def test_retry_limit_is_passed_to_every_model() -> None:
    """Both models use our retry setting instead of their library defaults."""
    models = build_chat_models(make_settings(llm_max_retries=1))

    assert all(isinstance(model, ChatGoogleGenerativeAI | ChatOpenRouter) for model in models)
    assert [model.max_retries for model in models] == [1, 1]  # type: ignore[attr-defined]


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
    """A chat model whose structured output returns a preset answer or raises a preset error."""

    outcome: Any
    # Records every schema this model was asked to answer in, and the method requested.
    schemas: list[Any] = Field(default_factory=list)
    methods: list[Any] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "fake"

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> ChatResult:
        raise NotImplementedError("Only structured output is used in these tests.")

    def with_structured_output(
        self, schema: dict[str, Any] | type, *, include_raw: bool = False, **kwargs: Any
    ) -> Runnable[LanguageModelInput, dict[str, Any] | BaseModel]:
        self.schemas.append(schema)
        self.methods.append(kwargs.get("method"))

        def answer(_: LanguageModelInput) -> BaseModel:
            if isinstance(self.outcome, Exception):
                raise self.outcome
            result: BaseModel = self.outcome
            return result

        return RunnableLambda(answer)

    def bind_tools(self, tools: Any, *, tool_choice: Any = None, **kwargs: Any) -> Any:
        self.methods.append(tool_choice)
        return RunnableLambda(lambda _: self.outcome)


def test_structured_output_uses_the_primary_when_it_succeeds() -> None:
    """A working primary answers; the fallback is never asked."""
    primary = FakeChatModel(outcome=Answer(text="from primary"))
    fallback = FakeChatModel(outcome=Answer(text="from fallback"))

    result = with_structured_output((primary, fallback), Answer).invoke("prompt")

    assert result == Answer(text="from primary")


def test_structured_output_falls_back_when_the_primary_fails() -> None:
    """If the primary raises (outage, quota, invalid output), the fallback answers instead."""
    primary = FakeChatModel(outcome=RuntimeError("quota exceeded"))
    fallback = FakeChatModel(outcome=Answer(text="from fallback"))

    result = with_structured_output((primary, fallback), Answer).invoke("prompt")

    assert result == Answer(text="from fallback")


def test_structured_output_raises_when_every_model_fails() -> None:
    """When all models fail, the error surfaces instead of returning nothing."""
    primary = FakeChatModel(outcome=RuntimeError("primary down"))
    fallback = FakeChatModel(outcome=RuntimeError("fallback down"))

    with pytest.raises(RuntimeError):
        with_structured_output((primary, fallback), Answer).invoke("prompt")


def test_schema_is_bound_to_every_model() -> None:
    """Each model gets the same schema via native JSON output, so every answer has one shape."""
    primary = FakeChatModel(outcome=Answer(text="ok"))
    fallback = FakeChatModel(outcome=Answer(text="ok"))

    with_structured_output((primary, fallback), Answer)

    assert primary.schemas == [Answer]
    assert fallback.schemas == [Answer]
    assert primary.methods == fallback.methods == ["json_schema"]


def test_single_model_works_without_a_fallback_chain() -> None:
    """One model is used directly."""
    only = FakeChatModel(outcome=Answer(text="only"))

    result = with_structured_output((only,), Answer).invoke("prompt")

    assert result == Answer(text="only")


def test_no_models_is_rejected() -> None:
    """An empty model list is a programming error, reported immediately."""
    with pytest.raises(ValueError, match="At least one chat model"):
        with_structured_output((), Answer)


def test_tools_are_required_for_every_model() -> None:
    """Each model must call a tool, so mandatory research can't be skipped by any model."""
    primary = FakeChatModel(outcome=Answer(text="ok"))
    fallback = FakeChatModel(outcome=Answer(text="ok"))

    with_required_tools((primary, fallback), [])

    assert primary.methods == fallback.methods == ["any"]
