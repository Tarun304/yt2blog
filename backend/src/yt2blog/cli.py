"""Command-line entry point: `yt2blog <youtube-url>`.

Results go to stdout; logs and error messages go to stderr, so output can be piped or saved
without mixing the two.
"""

import argparse
import io
import sys
import textwrap
from collections.abc import Sequence

from loguru import logger

from yt2blog.config import get_settings
from yt2blog.errors import Yt2BlogError
from yt2blog.logging_config import setup_logging
from yt2blog.schemas.video import Transcript, VideoMetadata
from yt2blog.services.youtube import fetch_metadata, fetch_transcript, parse_video_id

EXIT_OK = 0
EXIT_FAILED = 1
PREVIEW_CHARACTERS = 300


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Read command-line arguments; argparse exits with a usage message if they're invalid."""
    parser = argparse.ArgumentParser(
        prog="yt2blog",
        description="Generate a blog post from a YouTube video.",
    )
    parser.add_argument("url", help="YouTube video URL or 11-character video ID")
    return parser.parse_args(argv)


def _use_utf8_output() -> None:
    """Write stdout and stderr as UTF-8 so titles and captions in any language can be printed.

    When output is piped on Windows, Python falls back to a legacy encoding that can't
    represent characters such as "♪" and would crash.
    """
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8", errors="replace")


def _format_summary(metadata: VideoMetadata, transcript: Transcript) -> str:
    """Build a short, readable summary of the ingested video."""
    source = "auto-generated" if transcript.is_generated else "human-written"
    if transcript.translated_from:
        source += f", translated from {transcript.translated_from}"

    word_count = len(transcript.text.split())
    size = f"{len(transcript.segments)} segments, {word_count:,} words"
    preview = textwrap.shorten(transcript.text, width=PREVIEW_CHARACTERS, placeholder=" ...")

    return "\n".join(
        [
            f"Title:      {metadata.title}",
            f"Channel:    {metadata.channel_name}",
            f"URL:        {metadata.url}",
            f"Transcript: {transcript.language_code} ({source}), {size}",
            "",
            preview,
        ]
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return the process exit code."""
    _use_utf8_output()
    args = _parse_args(argv)
    settings = get_settings()
    setup_logging(settings)

    try:
        video_id = parse_video_id(args.url)
        metadata = fetch_metadata(video_id, timeout_seconds=settings.http_timeout_seconds)
        transcript = fetch_transcript(video_id, timeout_seconds=settings.http_timeout_seconds)
    except Yt2BlogError as exc:
        # An expected failure: one readable line for the user, the full cause chain at DEBUG.
        logger.error("{}", exc)
        logger.opt(exception=exc).debug("Details of the failure above")
        return EXIT_FAILED

    print(_format_summary(metadata, transcript))
    return EXIT_OK
