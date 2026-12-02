"""Command-line entry point."""

from loguru import logger

from yt2blog.config import get_settings
from yt2blog.logging_config import setup_logging


def main() -> None:
    """Start the application: load settings, configure logging, then run."""
    settings = get_settings()
    setup_logging(settings)
    logger.info("yt2blog started in {} mode", settings.app_env)
