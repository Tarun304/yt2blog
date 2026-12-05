"""Command-line entry point: `yt2blog <youtube-url> [--output post.md]`.

The post goes to stdout or a file; logs and error messages go to stderr, so output can be
piped or saved without mixing the two.
"""

import argparse
import io
import sys
from collections.abc import Sequence
from pathlib import Path

from loguru import logger

from yt2blog.config import get_settings
from yt2blog.errors import Yt2BlogError
from yt2blog.logging_config import setup_logging
from yt2blog.pipeline.graph import build_graph, generate_blog
from yt2blog.pipeline.state import PipelineContext
from yt2blog.services.search import build_search_tool
from yt2blog.tracing import flush_traces, setup_tracing

EXIT_OK = 0
EXIT_FAILED = 1


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Read command-line arguments; argparse exits with a usage message if they're invalid."""
    parser = argparse.ArgumentParser(
        prog="yt2blog",
        description="Generate an SEO-friendly blog post from a YouTube video.",
    )
    parser.add_argument("url", help="YouTube video URL or 11-character video ID")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="save the post to this Markdown file instead of printing it",
    )
    return parser.parse_args(argv)


def _use_utf8_output() -> None:
    """Write stdout and stderr as UTF-8 so posts and titles in any language can be printed.

    When output is piped on Windows, Python falls back to a legacy encoding that can't
    represent many characters and would crash.
    """
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8", errors="replace")


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return the process exit code."""
    _use_utf8_output()
    args = _parse_args(argv)
    settings = get_settings()
    setup_logging(settings)
    setup_tracing(settings)

    search = build_search_tool(settings)
    graph = build_graph(search)
    context = PipelineContext.from_settings(settings, search)

    try:
        post = generate_blog(graph, args.url, context)
    except Yt2BlogError as exc:
        # An expected failure: one readable line for the user, the full cause chain at DEBUG.
        logger.error("{}", exc)
        logger.opt(exception=exc).debug("Details of the failure above")
        return EXIT_FAILED
    finally:
        # Runs on success and failure, so traces of failed runs reach LangSmith too.
        flush_traces()

    # The SEO data goes to the logs; the article goes to stdout or the file.
    logger.info("SEO title: {}", post.seo.title)
    logger.info("Meta description: {}", post.seo.meta_description)
    logger.info("Slug: {}", post.seo.slug)
    logger.info("Keywords: {}", ", ".join(post.seo.keywords))

    if args.output is None:
        print(post.markdown, end="")
        return EXIT_OK

    try:
        args.output.write_text(post.markdown, encoding="utf-8")
    except OSError as exc:
        logger.error("Couldn't save the post to {}: {}", args.output, exc.strerror or exc)
        return EXIT_FAILED

    logger.info("Saved the post to {}", args.output)
    return EXIT_OK
