"""Logging setup, called once by each entry point (CLI now, API later)."""

import inspect
import logging
import sys

from loguru import logger

from yt2blog.config import Settings


class InterceptHandler(logging.Handler):
    """Send records from Python's standard logging (used by libraries) to Loguru."""

    def emit(self, record: logging.LogRecord) -> None:
        # Use Loguru's level with the same name, or the numeric level if it has no match.
        level: str | int
        try:
            level = logger.level(record.levelname).name
        except ValueError:
            level = record.levelno

        # Walk up past the logging module so the log shows the library's file and line.
        frame, depth = inspect.currentframe(), 0
        while frame and (depth == 0 or frame.f_code.co_filename == logging.__file__):
            frame = frame.f_back
            depth += 1

        logger.opt(depth=depth, exception=record.exc_info).log(level, record.getMessage())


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
    # Library logs (LLM clients, HTTP) then share the same format, level and destination.
    logging.basicConfig(handlers=[InterceptHandler()], level=settings.log_level, force=True)
