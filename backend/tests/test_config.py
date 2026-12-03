"""Tests for application settings loading and validation."""

import pytest
from pydantic import ValidationError

from yt2blog.config import Settings

# Every environment variable that Settings reads.
ENV_VARS = ("APP_ENV", "LOG_LEVEL", "LOG_JSON", "HTTP_TIMEOUT_SECONDS")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove settings variables from the environment so the host machine can't affect tests."""
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def test_defaults() -> None:
    """With no environment variables set, development defaults are used."""
    # _env_file=None ignores any local .env file so only the code defaults apply.
    settings = Settings(_env_file=None)

    assert settings.app_env == "development"
    assert settings.log_level == "INFO"
    assert settings.log_json is False
    assert settings.http_timeout_seconds == 10.0


def test_environment_variables_override_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """Environment variables take precedence over defaults and are converted to their types."""
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    # A string in the environment should become a real boolean.
    monkeypatch.setenv("LOG_JSON", "true")
    # A string in the environment should become a real number.
    monkeypatch.setenv("HTTP_TIMEOUT_SECONDS", "2.5")

    settings = Settings(_env_file=None)

    assert settings.app_env == "production"
    assert settings.log_level == "DEBUG"
    assert settings.log_json is True
    assert settings.http_timeout_seconds == 2.5


# Runs once per (name, value) pair, so each invalid input is reported as its own test case.
@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("APP_ENV", "staging"),
        ("LOG_LEVEL", "LOUD"),
        # Zero would fail every request; over 60 seconds a stuck call holds a worker too long.
        ("HTTP_TIMEOUT_SECONDS", "0"),
        ("HTTP_TIMEOUT_SECONDS", "61"),
    ],
)
def test_invalid_values_are_rejected(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    """Values outside the allowed range fail at load time instead of being silently accepted."""
    monkeypatch.setenv(name, value)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)
