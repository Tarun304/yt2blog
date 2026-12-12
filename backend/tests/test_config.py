"""Tests for application settings loading and validation."""

import pytest
from pydantic import ValidationError

from yt2blog.config import Settings

# Every environment variable that Settings reads.
ENV_VARS = (
    "APP_ENV",
    "LOG_LEVEL",
    "LOG_JSON",
    "HTTP_TIMEOUT_SECONDS",
    "LLM_PROVIDER",
    "LLM_MODEL",
    "LLM_FALLBACK_PROVIDER",
    "LLM_FALLBACK_MODEL",
    "LLM_TIMEOUT_SECONDS",
    "LLM_MAX_RETRIES",
    "OPENROUTER_API_KEY",
    "GEMINI_API_KEY",
    "LANGSMITH_TRACING",
    "LANGSMITH_API_KEY",
    "LANGSMITH_PROJECT",
    "LANGSMITH_ENDPOINT",
    "TAVILY_API_KEY",
    "DATABASE_URL",
    "SUPADATA_API_KEY",
)

# Fake key values; tests never use real keys.
OPENROUTER_TEST_KEY = "test-openrouter-key"
GEMINI_TEST_KEY = "test-gemini-key"


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start every test from a known environment with only the required settings."""
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    # The primary LLM is required; Gemini is configured here, so its key is required too.
    monkeypatch.setenv("LLM_PROVIDER", "google_genai")
    monkeypatch.setenv("LLM_MODEL", "test-model")
    monkeypatch.setenv("GEMINI_API_KEY", GEMINI_TEST_KEY)
    # Research always runs, so a valid configuration also needs the search key.
    monkeypatch.setenv("TAVILY_API_KEY", "test-tavily-key")


def test_defaults() -> None:
    """With only the required settings, development defaults are used."""
    # _env_file=None ignores any local .env file so only the code defaults apply.
    settings = Settings(_env_file=None)

    assert settings.app_env == "development"
    assert settings.log_level == "INFO"
    assert settings.log_json is False
    assert settings.http_timeout_seconds == 10.0
    assert settings.llm_provider == "google_genai"
    assert settings.llm_model == "test-model"
    assert settings.llm_fallback_provider is None
    assert settings.llm_fallback_model is None
    assert settings.llm_timeout_seconds == 600.0
    assert settings.llm_max_retries == 2
    assert settings.langsmith_tracing is False
    assert settings.database_url is None
    assert settings.supadata_api_key is None


def test_environment_variables_override_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """Environment variables take precedence over defaults and are converted to their types."""
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    # A string in the environment should become a real boolean.
    monkeypatch.setenv("LOG_JSON", "true")
    # A string in the environment should become a real number.
    monkeypatch.setenv("HTTP_TIMEOUT_SECONDS", "2.5")
    monkeypatch.setenv("LLM_MODEL", "some-vendor/some-model")
    monkeypatch.setenv("LLM_MAX_RETRIES", "3")

    settings = Settings(_env_file=None)

    assert settings.app_env == "production"
    assert settings.log_level == "DEBUG"
    assert settings.log_json is True
    assert settings.http_timeout_seconds == 2.5
    assert settings.llm_model == "some-vendor/some-model"
    assert settings.llm_max_retries == 3


def test_database_url_is_hidden_from_output(monkeypatch: pytest.MonkeyPatch) -> None:
    """The connection string contains the database password, so it never appears in reprs."""
    url = "postgresql://app:test-password@localhost:5432/yt2blog"
    monkeypatch.setenv("DATABASE_URL", url)

    settings = Settings(_env_file=None)

    assert settings.database_url is not None
    assert settings.database_url.get_secret_value() == url
    assert "test-password" not in repr(settings)


# Runs once per (name, value) pair, so each invalid input is reported as its own test case.
@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("APP_ENV", "staging"),
        ("LOG_LEVEL", "LOUD"),
        # Zero would fail every request; over 60 seconds a stuck call holds a worker too long.
        ("HTTP_TIMEOUT_SECONDS", "0"),
        ("HTTP_TIMEOUT_SECONDS", "61"),
        # Only providers with installed integrations are accepted.
        ("LLM_PROVIDER", "openai"),
        ("LLM_TIMEOUT_SECONDS", "0"),
        # Zero retries can make a client fall back to an hour-long retry window.
        ("LLM_MAX_RETRIES", "0"),
        ("LLM_MAX_RETRIES", "6"),
    ],
)
def test_invalid_values_are_rejected(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    """Values outside the allowed range fail at load time instead of being silently accepted."""
    monkeypatch.setenv(name, value)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


@pytest.mark.parametrize("name", ["LLM_PROVIDER", "LLM_MODEL"])
@pytest.mark.parametrize("value", [None, ""])
def test_missing_or_blank_primary_llm_is_rejected(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str | None
) -> None:
    """The primary LLM has no default, so leaving it unset stops the app at startup."""
    if value is None:
        monkeypatch.delenv(name)
    else:
        monkeypatch.setenv(name, value)

    with pytest.raises(ValidationError, match=name.lower()):
        Settings(_env_file=None)


@pytest.mark.parametrize("value", [None, ""])
def test_missing_or_blank_primary_key_is_rejected(
    monkeypatch: pytest.MonkeyPatch, value: str | None
) -> None:
    """The primary provider's key must be present; a blank value counts as missing."""
    if value is None:
        monkeypatch.delenv("GEMINI_API_KEY")
    else:
        monkeypatch.setenv("GEMINI_API_KEY", value)

    with pytest.raises(ValidationError, match="GEMINI_API_KEY must be set"):
        Settings(_env_file=None)


def test_fallback_is_accepted_when_fully_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    """A fallback with both provider and model, plus its key, loads successfully."""
    monkeypatch.setenv("LLM_FALLBACK_PROVIDER", "openrouter")
    monkeypatch.setenv("LLM_FALLBACK_MODEL", "openrouter/test-model")
    monkeypatch.setenv("OPENROUTER_API_KEY", OPENROUTER_TEST_KEY)

    settings = Settings(_env_file=None)

    assert settings.llm_fallback_provider == "openrouter"
    assert settings.llm_fallback_model == "openrouter/test-model"


@pytest.mark.parametrize(
    "fallback_env",
    [
        # Provider without a model, and model without a provider.
        {"LLM_FALLBACK_PROVIDER": "openrouter", "OPENROUTER_API_KEY": OPENROUTER_TEST_KEY},
        {"LLM_FALLBACK_MODEL": "openrouter/test-model", "OPENROUTER_API_KEY": OPENROUTER_TEST_KEY},
    ],
)
def test_half_configured_fallback_is_rejected(
    monkeypatch: pytest.MonkeyPatch, fallback_env: dict[str, str]
) -> None:
    """Setting only one of the two fallback variables is a configuration mistake."""
    for name, value in fallback_env.items():
        monkeypatch.setenv(name, value)

    with pytest.raises(ValidationError, match="Set both"):
        Settings(_env_file=None)


def test_fallback_without_its_key_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """A configured fallback provider must have its own API key."""
    monkeypatch.setenv("LLM_FALLBACK_PROVIDER", "openrouter")
    monkeypatch.setenv("LLM_FALLBACK_MODEL", "openrouter/test-model")

    with pytest.raises(ValidationError, match="OPENROUTER_API_KEY must be set"):
        Settings(_env_file=None)


def test_api_keys_are_hidden_when_printed() -> None:
    """Keys don't appear in the settings' repr, so logging settings can't leak them."""
    settings = Settings(_env_file=None)

    assert GEMINI_TEST_KEY not in repr(settings)
    assert GEMINI_TEST_KEY not in str(settings)
    # The real value is still available to code that explicitly asks for it.
    key = settings.api_key_for("google_genai")
    assert key is not None
    assert key.get_secret_value() == GEMINI_TEST_KEY


def test_tracing_without_api_key_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """Switching tracing on without a LangSmith key fails at startup."""
    monkeypatch.setenv("LANGSMITH_TRACING", "true")

    with pytest.raises(ValidationError, match="LANGSMITH_API_KEY must be set"):
        Settings(_env_file=None)


def test_missing_search_key_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """Research is mandatory, so the app refuses to start without a Tavily key."""
    monkeypatch.delenv("TAVILY_API_KEY")

    with pytest.raises(ValidationError, match="tavily_api_key"):
        Settings(_env_file=None)
