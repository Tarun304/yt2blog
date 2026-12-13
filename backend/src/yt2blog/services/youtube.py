"""YouTube ingestion: turn a URL into validated video metadata and a transcript.

This is the only module that talks to YouTube or imports its client libraries; when
YouTube refuses the transcript request, it can fall back to `services.supadata`. Every
failure leaves it as one of the errors in `yt2blog.errors`, with the original exception
kept as the cause for the logs.
"""

import re
from typing import Any
from urllib.parse import parse_qs, urlparse

import httpx
import requests
from loguru import logger
from pydantic import SecretStr, ValidationError
from tenacity import (
    RetryCallState,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)
from youtube_transcript_api import (
    AgeRestricted,
    CouldNotRetrieveTranscript,
    FailedToCreateConsentCookie,
    FetchedTranscript,
    InvalidVideoId,
    NoTranscriptFound,
    NotTranslatable,
    PoTokenRequired,
    RequestBlocked,
    TranscriptList,
    TranscriptsDisabled,
    TranslationLanguageNotAvailable,
    VideoUnavailable,
    VideoUnplayable,
    YouTubeRequestFailed,
    YouTubeTranscriptApi,
)
from youtube_transcript_api import Transcript as CaptionTrack

from yt2blog.errors import (
    InvalidVideoURLError,
    TranscriptUnavailableError,
    VideoUnavailableError,
    YouTubeBlockedError,
    YouTubeUnreachableError,
    Yt2BlogError,
)
from yt2blog.schemas.video import (
    VIDEO_ID_PATTERN,
    Transcript,
    TranscriptSegment,
    VideoMetadata,
)
from yt2blog.services import supadata

OEMBED_URL = "https://www.youtube.com/oembed"
TARGET_LANGUAGE = "en"
# Generic client name sent to oEmbed; identifies the app without any personal details.
USER_AGENT = "yt2blog/0.1"
# Total tries per request, including the first one.
MAX_ATTEMPTS = 3

_VIDEO_ID_RE = re.compile(VIDEO_ID_PATTERN)
# Hosts that carry the ID in the query (?v=) or after a path prefix such as /shorts/.
_YOUTUBE_HOSTS = frozenset(
    {
        "youtube.com",
        "www.youtube.com",
        "m.youtube.com",
        "music.youtube.com",
        "youtube-nocookie.com",
        "www.youtube-nocookie.com",
    }
)
# Short-link hosts that carry the ID as the first path part: youtu.be/<id>.
_SHORT_LINK_HOSTS = frozenset({"youtu.be", "www.youtu.be"})
_ID_PATH_PREFIXES = frozenset({"shorts", "embed", "live", "v"})
# oEmbed answers with these codes for missing, private or non-embeddable videos.
_OEMBED_UNAVAILABLE_STATUSES = frozenset({400, 401, 403, 404})


def parse_video_id(url_or_id: str) -> str:
    """Return the 11-character video ID from a YouTube URL, or the input itself if it is an ID."""
    text = url_or_id.strip()
    if _VIDEO_ID_RE.fullmatch(text):
        return text

    # Accept links pasted without a scheme, such as "youtu.be/<id>".
    if "://" not in text:
        text = f"https://{text}"

    try:
        parsed = urlparse(text)
    except ValueError as exc:
        raise InvalidVideoURLError() from exc

    host = parsed.hostname or ""
    path_parts = [part for part in parsed.path.split("/") if part]
    candidate: str | None = None

    if host in _SHORT_LINK_HOSTS and path_parts:
        candidate = path_parts[0]
    elif host in _YOUTUBE_HOSTS:
        if path_parts == ["watch"]:
            values = parse_qs(parsed.query).get("v")
            candidate = values[0] if values else None
        elif len(path_parts) >= 2 and path_parts[0] in _ID_PATH_PREFIXES:
            candidate = path_parts[1]

    if candidate is None or not _VIDEO_ID_RE.fullmatch(candidate):
        raise InvalidVideoURLError()
    return candidate


def _log_retry(state: RetryCallState) -> None:
    """Log a failed attempt, with its underlying cause, before the next try."""
    error = state.outcome.exception() if state.outcome else None
    cause = error.__cause__ if error else None
    logger.warning(
        "YouTube request failed (attempt {}/{}), retrying: {!r}",
        state.attempt_number,
        MAX_ATTEMPTS,
        cause or error,
    )


# Retries only failures that can succeed on another try, waiting about 1s then 2s (plus jitter).
# After the last attempt the original error is raised unchanged.
_retry_transient_errors = retry(
    retry=retry_if_exception_type(YouTubeUnreachableError),
    stop=stop_after_attempt(MAX_ATTEMPTS),
    wait=wait_exponential_jitter(initial=1, max=8),
    before_sleep=_log_retry,
    reraise=True,
)


def _oembed_error(status_code: int) -> Yt2BlogError:
    """Map a failed oEmbed HTTP status code to the matching application error."""
    if status_code in _OEMBED_UNAVAILABLE_STATUSES:
        return VideoUnavailableError(
            "This video is unavailable. It may be private, deleted, or not allow embedding."
        )
    if status_code == 429:
        return YouTubeBlockedError()
    return YouTubeUnreachableError()


@_retry_transient_errors
def fetch_metadata(video_id: str, *, timeout_seconds: float) -> VideoMetadata:
    """Fetch the title, channel and thumbnail from YouTube's public oEmbed endpoint."""
    params = {"url": f"https://www.youtube.com/watch?v={video_id}", "format": "json"}

    try:
        with httpx.Client(
            timeout=timeout_seconds,
            headers={"User-Agent": USER_AGENT},
            follow_redirects=True,
        ) as client:
            response = client.get(OEMBED_URL, params=params)
            response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        raise _oembed_error(exc.response.status_code) from exc
    except httpx.TransportError as exc:
        # Timeouts, DNS failures and dropped connections.
        raise YouTubeUnreachableError() from exc

    try:
        data = response.json()
        metadata = VideoMetadata(
            video_id=video_id,
            title=data["title"],
            channel_name=data["author_name"],
            channel_url=data.get("author_url"),
            thumbnail_url=data.get("thumbnail_url"),
        )
    except (ValueError, KeyError, TypeError, ValidationError) as exc:
        # The body wasn't the JSON shape oEmbed documents, e.g. an error page or a changed format.
        raise YouTubeUnreachableError() from exc

    logger.info("Fetched metadata for video {}", video_id)
    return metadata


class _TimeoutSession(requests.Session):
    """A requests session that applies a default timeout, which requests never does on its own."""

    def __init__(self, timeout_seconds: float) -> None:
        super().__init__()
        self._timeout_seconds = timeout_seconds

    def request(self, method: Any, url: Any, *args: Any, **kwargs: Any) -> requests.Response:
        kwargs.setdefault("timeout", self._timeout_seconds)
        return super().request(method, url, *args, **kwargs)


def _is_english(language_code: str) -> bool:
    """True for "en" and regional variants such as "en-GB"."""
    return language_code == TARGET_LANGUAGE or language_code.startswith(f"{TARGET_LANGUAGE}-")


def _select_track(tracks: TranscriptList) -> tuple[CaptionTrack, str | None]:
    """Pick the best captions: English, then YouTube's translation to English, then any language.

    Returns the track and, when it is YouTube's translation, the original language code.
    A track in another language is returned as is; the LLM reads it and writes in English.
    """
    # Tracks are listed human-written first, then auto-generated, so the first match is the best.
    for track in tracks:
        if _is_english(track.language_code):
            return track, None

    for track in tracks:
        if any(lang.language_code == TARGET_LANGUAGE for lang in track.translation_languages):
            return track.translate(TARGET_LANGUAGE), track.language_code

    for track in tracks:
        return track, None

    raise TranscriptUnavailableError()


def _to_transcript(fetched: FetchedTranscript, translated_from: str | None) -> Transcript:
    """Convert the library's result into our schema, dropping caption lines with no text."""
    segments = []
    for snippet in fetched.snippets:
        # Captions wrap long lines with newlines; collapse all whitespace into single spaces.
        text = " ".join(snippet.text.split())
        if text:
            segments.append(
                TranscriptSegment(text=text, start=snippet.start, duration=snippet.duration)
            )

    if not segments:
        raise TranscriptUnavailableError("This video's transcript is empty.")

    return Transcript(
        video_id=fetched.video_id,
        language_code=fetched.language_code,
        is_generated=fetched.is_generated,
        translated_from=translated_from,
        segments=tuple(segments),
    )


def fetch_transcript(
    video_id: str, *, timeout_seconds: float, supadata_api_key: SecretStr | None = None
) -> Transcript:
    """Fetch the video's transcript from YouTube, or from Supadata if YouTube refuses this server.

    Supadata is used when YouTube blocks the request or still fails after the retries; cloud
    hosts get both kinds of refusal. Without a Supadata key, the YouTube error is raised.
    """
    try:
        return _fetch_from_youtube(video_id, timeout_seconds=timeout_seconds)
    except (YouTubeBlockedError, YouTubeUnreachableError) as exc:
        if supadata_api_key is None:
            raise
        logger.warning(
            "YouTube transcript request failed ({!r}); fetching it from Supadata",
            exc.__cause__ or exc,
        )
        return supadata.fetch_transcript(video_id, api_key=supadata_api_key)


@_retry_transient_errors
def _fetch_from_youtube(video_id: str, *, timeout_seconds: float) -> Transcript:
    """Fetch the best available transcript for a video from YouTube, preferring English."""
    try:
        with _TimeoutSession(timeout_seconds) as session:
            # A new client per call, because the library's client is not thread-safe.
            api = YouTubeTranscriptApi(http_client=session)
            track, translated_from = _select_track(api.list(video_id))
            fetched = track.fetch()
    except (RequestBlocked, FailedToCreateConsentCookie, PoTokenRequired) as exc:
        # YouTube's bot protection; retrying from the same server makes it worse, not better.
        raise YouTubeBlockedError() from exc
    except AgeRestricted as exc:
        raise VideoUnavailableError(
            "This video is age-restricted, so its transcript can't be read."
        ) from exc
    except (VideoUnavailable, VideoUnplayable, InvalidVideoId) as exc:
        raise VideoUnavailableError() from exc
    except TranscriptsDisabled as exc:
        raise TranscriptUnavailableError(
            "Captions are turned off for this video, so there is no transcript."
        ) from exc
    except (NoTranscriptFound, NotTranslatable, TranslationLanguageNotAvailable) as exc:
        raise TranscriptUnavailableError() from exc
    except (YouTubeRequestFailed, requests.RequestException) as exc:
        # HTTP errors from YouTube, plus timeouts and connection failures the library doesn't wrap.
        raise YouTubeUnreachableError() from exc
    except CouldNotRetrieveTranscript as exc:
        # Any remaining library failure, e.g. YouTube changed its page format.
        raise YouTubeUnreachableError() from exc

    transcript = _to_transcript(fetched, translated_from)
    logger.info(
        "Fetched transcript for video {}: language={}, generated={}, translated_from={}, "
        "segments={}",
        video_id,
        transcript.language_code,
        transcript.is_generated,
        transcript.translated_from,
        len(transcript.segments),
    )
    return transcript
