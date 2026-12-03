"""Application settings loaded from environment variables and an optional .env file."""

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration, validated when loaded."""

    # Read a local .env file if present; real environment variables take precedence.
    # Variables meant for other tools are ignored instead of causing an error.
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Each field is read from the upper-case environment variable of the same name.
    app_env: Literal["development", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_json: bool = False

    # Maximum seconds to wait on any single request to YouTube before giving up.
    http_timeout_seconds: float = Field(default=10.0, gt=0, le=60)


# Cached so the environment is read once and every caller shares the same instance.
@lru_cache
def get_settings() -> Settings:
    """Return the application settings, loading them on first use."""
    return Settings()
