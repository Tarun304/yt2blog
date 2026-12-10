"""Tests for copying LangSmith settings into the environment that LangChain reads."""

import os
from typing import Any

import pytest

from yt2blog.config import Settings
from yt2blog.tracing import setup_tracing

TRACING_VARS = ("LANGSMITH_TRACING", "LANGSMITH_API_KEY", "LANGSMITH_PROJECT", "LANGSMITH_ENDPOINT")


@pytest.fixture(autouse=True)
def clean_tracing_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start each test without tracing variables; monkeypatch restores them afterwards."""
    for name in TRACING_VARS:
        monkeypatch.delenv(name, raising=False)


def make_settings(**overrides: Any) -> Settings:
    """Settings with a fake LLM and key, ignoring the real .env file."""
    return Settings(
        _env_file=None,
        llm_provider="google_genai",
        llm_model="test-model",
        gemini_api_key="test-gemini-key",
        tavily_api_key="test-tavily-key",
        **overrides,
    )


def test_tracing_on_exports_langsmith_settings() -> None:
    """With tracing on, LangChain finds the key, project and endpoint in the environment."""
    setup_tracing(
        make_settings(
            langsmith_tracing=True,
            langsmith_api_key="test-langsmith-key",
            langsmith_project="test-project",
        )
    )

    assert os.environ["LANGSMITH_TRACING"] == "true"
    assert os.environ["LANGSMITH_API_KEY"] == "test-langsmith-key"
    assert os.environ["LANGSMITH_PROJECT"] == "test-project"
    assert os.environ["LANGSMITH_ENDPOINT"] == "https://api.smith.langchain.com"


def test_tracing_off_is_explicit_and_exports_no_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """With tracing off, a value left in the shell is overridden and no key is exported."""
    monkeypatch.setenv("LANGSMITH_TRACING", "true")

    setup_tracing(make_settings(langsmith_tracing=False))

    assert os.environ["LANGSMITH_TRACING"] == "false"
    assert "LANGSMITH_API_KEY" not in os.environ
