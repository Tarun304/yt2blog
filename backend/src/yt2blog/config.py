"""Application settings loaded from environment variables and an optional .env file."""

from functools import lru_cache
from typing import Literal, Self

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Providers we have installed integrations for; init_chat_model uses these names.
LLMProvider = Literal["openrouter", "google_genai"]

# The settings field that holds each provider's API key.
_API_KEY_FIELDS: dict[str, str] = {
    "openrouter": "openrouter_api_key",
    "google_genai": "gemini_api_key",
}


class Settings(BaseSettings):
    """Application configuration, validated when loaded."""

    # Read a local .env file if present; real environment variables take precedence.
    # Variables meant for other tools are ignored instead of causing an error.
    # Empty values such as `OPENROUTER_API_KEY=` count as unset, so a blank key fails at startup.
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", env_ignore_empty=True)

    # Each field is read from the upper-case environment variable of the same name.
    app_env: Literal["development", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_json: bool = False

    # Maximum seconds to wait on any single request to YouTube before giving up.
    http_timeout_seconds: float = Field(default=10.0, gt=0, le=60)

    # Primary LLM, plus an optional fallback used when the primary fails.
    llm_provider: LLMProvider = "google_genai"
    llm_model: str = Field(default="gemini-3.8-flash", min_length=1)
    llm_fallback_provider: LLMProvider | None = None
    llm_fallback_model: str | None = Field(default=None, min_length=1)

    # Seconds to wait for one LLM response; writing a full post can take a while.
    llm_timeout_seconds: float = Field(default=120.0, gt=0, le=600)
    # At least 1: some clients treat 0 as "use the library default", which can retry for an hour.
    llm_max_retries: int = Field(default=2, ge=1, le=5)

    # SecretStr hides the value in logs, reprs and tracebacks. Keys have no default; each
    # configured provider must have its key set (checked below).
    openrouter_api_key: SecretStr | None = None
    gemini_api_key: SecretStr | None = None

    @model_validator(mode="after")
    def _check_llm_configuration(self) -> Self:
        """Fail at startup if the fallback is half-configured or a provider has no API key."""
        if (self.llm_fallback_provider is None) != (self.llm_fallback_model is None):
            raise ValueError("Set both LLM_FALLBACK_PROVIDER and LLM_FALLBACK_MODEL, or neither.")

        for provider in (self.llm_provider, self.llm_fallback_provider):
            if provider is not None and self.api_key_for(provider) is None:
                env_var = _API_KEY_FIELDS[provider].upper()
                raise ValueError(f"{env_var} must be set because {provider} is configured.")
        return self

    def api_key_for(self, provider: LLMProvider) -> SecretStr | None:
        """Return the configured API key for a provider, or None if it isn't set."""
        key: SecretStr | None = getattr(self, _API_KEY_FIELDS[provider])
        return key


# Cached so the environment is read once and every caller shares the same instance.
@lru_cache
def get_settings() -> Settings:
    """Return the application settings, loading them on first use."""
    return Settings()
