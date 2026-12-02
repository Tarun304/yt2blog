"""Logging setup, called once by each entry point (CLI now, API later)."""

import sys

from loguru import logger

from yt2blog.config import Settings


def setup_logging(settings: Settings) -> None:
    """Replace Loguru's default handler with one configured from settings."""
    logger.remove()
    logger.add(
        sys.stderr,
        level=settings.log_level,
        # One JSON object per line in production so log platforms can search fields.
        serialize=settings.log_json,
        # Variable values in tracebacks can expose secrets, so only show them in development.
        diagnose=settings.app_env == "development",
    )
