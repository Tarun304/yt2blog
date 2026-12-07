"""Tests for frontend settings. `_env_file=None` keeps a local .env from affecting the results."""

import pytest
from pydantic import ValidationError

from yt2blog_ui.config import Settings


def test_defaults_to_the_local_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BACKEND_URL", raising=False)

    settings = Settings(_env_file=None)

    assert str(settings.backend_url) == "http://127.0.0.1:8000/"


def test_reads_backend_url_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BACKEND_URL", "https://api.example.com")

    settings = Settings(_env_file=None)

    assert settings.backend_url.host == "api.example.com"


def test_rejects_an_invalid_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BACKEND_URL", "localhost:8000")

    with pytest.raises(ValidationError):
        Settings(_env_file=None)
