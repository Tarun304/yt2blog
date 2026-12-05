"""LangSmith tracing setup, called once by each entry point after logging is configured."""

import os

from langchain_core.tracers.langchain import wait_for_all_tracers
from loguru import logger

from yt2blog.config import Settings


def setup_tracing(settings: Settings) -> None:
    """Turn LangSmith tracing on or off for every LangChain and LangGraph call in this process.

    LangChain reads its tracing configuration from environment variables, while ours is loaded
    into Settings from .env, so the values are copied into the process environment here.
    """
    # Set explicitly either way, so a value left in the shell can't silently override settings.
    os.environ["LANGSMITH_TRACING"] = "true" if settings.langsmith_tracing else "false"
    if not settings.langsmith_tracing or settings.langsmith_api_key is None:
        return

    os.environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key.get_secret_value()
    os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
    os.environ["LANGSMITH_ENDPOINT"] = settings.langsmith_endpoint
    logger.info("LangSmith tracing on: project {!r}", settings.langsmith_project)


def flush_traces() -> None:
    """Wait until pending traces have been sent.

    Traces upload in the background, so a short CLI run could otherwise exit before they arrive.
    """
    wait_for_all_tracers()
