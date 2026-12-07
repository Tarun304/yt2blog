"""Frontend settings loaded from environment variables and an optional .env file."""

from functools import lru_cache

from pydantic import HttpUrl
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Frontend configuration, validated when loaded."""

    # Real environment variables take precedence over .env; unrelated variables are ignored.
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", env_ignore_empty=True)

    # Base URL of the backend API, read from BACKEND_URL.
    backend_url: HttpUrl = HttpUrl("http://127.0.0.1:8000")


@lru_cache
def get_settings() -> Settings:
    """Return the settings, loading them on first use."""
    return Settings()
