"""Tests for the YouTube ingestion service. No test touches the network."""

from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any

import httpx
import pytest
import requests
from pydantic import SecretStr
from youtube_transcript_api import (
    AgeRestricted,
    FetchedTranscript,
    FetchedTranscriptSnippet,
    IpBlocked,
    NotTranslatable,
    PoTokenRequired,
    RequestBlocked,
    TranscriptsDisabled,
    VideoUnavailable,
    YouTubeDataUnparsable,
    YouTubeRequestFailed,
)

from yt2blog.errors import (
    InvalidVideoURLError,
    TranscriptUnavailableError,
    VideoUnavailableError,
    YouTubeBlockedError,
    YouTubeUnreachableError,
    Yt2BlogError,
)
from yt2blog.schemas.video import Transcript, TranscriptSegment
from yt2blog.services import youtube
from yt2blog.services.youtube import fetch_metadata, fetch_transcript, parse_video_id

VIDEO_ID = "abcDEF12345"
TIMEOUT = 5.0
SUPADATA_KEY = SecretStr("test-supadata-key")

OEMBED_BODY = {
    "title": "Video title",
    "author_name": "Channel name",
    "author_url": "https://www.youtube.com/@channel",
    "thumbnail_url": "https://i.ytimg.com/vi/abcDEF12345/hqdefault.jpg",
}

OEmbedHandler = Callable[[httpx.Request], httpx.Response]


@pytest.fixture(autouse=True)
def no_retry_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    """Skip the real waits between retries so tests stay fast."""
    for function in (fetch_metadata, youtube._fetch_from_youtube):
        monkeypatch.setattr(function.retry, "sleep", lambda seconds: None)


# URL parsing


@pytest.mark.parametrize(
    "url",
    [
        "https://www.youtube.com/watch?v=abcDEF12345",
        # Extra query parameters around the ID are ignored.
        "https://www.youtube.com/watch?feature=share&v=abcDEF12345&t=30s",
        "https://m.youtube.com/watch?v=abcDEF12345",
        "https://music.youtube.com/watch?v=abcDEF12345",
        "https://youtu.be/abcDEF12345?si=abc123",
        "https://www.youtube.com/shorts/abcDEF12345",
        "https://www.youtube.com/embed/abcDEF12345",
        "https://www.youtube.com/live/abcDEF12345",
        "https://www.youtube-nocookie.com/embed/abcDEF12345",
        # Pasted without a scheme, in upper case, or with surrounding spaces.
        "youtube.com/watch?v=abcDEF12345",
        "HTTPS://WWW.YOUTUBE.COM/watch?v=abcDEF12345",
        "  https://youtu.be/abcDEF12345  ",
        # A bare video ID is accepted as is.
        "abcDEF12345",
    ],
)
def test_parse_video_id_accepts_youtube_urls(url: str) -> None:
    """Every common YouTube link format resolves to the same video ID."""
    assert parse_video_id(url) == VIDEO_ID


@pytest.mark.parametrize(
    "url",
    [
        "",
        "not a url",
        # Right path and ID, but not a YouTube host.
        "https://evil.com/watch?v=abcDEF12345",
        "https://youtube.com.evil.com/watch?v=abcDEF12345",
        # YouTube host, but the ID is missing, too short or has invalid characters.
        "https://www.youtube.com/watch",
        "https://www.youtube.com/watch?v=short",
        "https://www.youtube.com/watch?v=dQw4w9WgXc!",
        # YouTube pages that aren't a single video.
        "https://www.youtube.com/@channel",
        "https://www.youtube.com/playlist?list=PL123",
        # Malformed URL that makes the parser itself fail.
        "http://[::1",
    ],
)
def test_parse_video_id_rejects_other_input(url: str) -> None:
    """Anything that isn't a single YouTube video raises InvalidVideoURLError."""
    with pytest.raises(InvalidVideoURLError):
        parse_video_id(url)


# Metadata (oEmbed)


@pytest.fixture
def mock_oembed(monkeypatch: pytest.MonkeyPatch) -> Callable[[OEmbedHandler], list[httpx.Request]]:
    """Send the service's HTTP calls to a fake handler instead of YouTube.

    Returns an installer; the list it returns collects every request the service made.
    """
    real_client = httpx.Client

    def install(handler: OEmbedHandler) -> list[httpx.Request]:
        seen: list[httpx.Request] = []

        def recording_handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return handler(request)

        # Same client the service builds, but with a fake transport instead of the network.
        def client_with_fake_transport(**kwargs: Any) -> httpx.Client:
            return real_client(transport=httpx.MockTransport(recording_handler), **kwargs)

        monkeypatch.setattr(youtube.httpx, "Client", client_with_fake_transport)
        return seen

    return install


def test_fetch_metadata_returns_video_details(
    mock_oembed: Callable[[OEmbedHandler], list[httpx.Request]],
) -> None:
    """A successful oEmbed response becomes a VideoMetadata, requested with our timeout."""
    seen = mock_oembed(lambda request: httpx.Response(200, json=OEMBED_BODY))

    metadata = fetch_metadata(VIDEO_ID, timeout_seconds=TIMEOUT)

    assert metadata.video_id == VIDEO_ID
    assert metadata.title == "Video title"
    assert metadata.channel_name == "Channel name"
    assert str(metadata.thumbnail_url) == OEMBED_BODY["thumbnail_url"]
    # The request asked about the right video, and every timeout phase uses our setting.
    assert seen[0].url.params["url"] == f"https://www.youtube.com/watch?v={VIDEO_ID}"
    assert set(seen[0].extensions["timeout"].values()) == {TIMEOUT}


@pytest.mark.parametrize(
    ("status_code", "expected_error"),
    [
        (400, VideoUnavailableError),
        (401, VideoUnavailableError),
        (403, VideoUnavailableError),
        (404, VideoUnavailableError),
        (429, YouTubeBlockedError),
    ],
)
def test_fetch_metadata_maps_permanent_errors_without_retrying(
    mock_oembed: Callable[[OEmbedHandler], list[httpx.Request]],
    status_code: int,
    expected_error: type[Yt2BlogError],
) -> None:
    """Errors that won't fix themselves are raised after a single request."""
    seen = mock_oembed(lambda request: httpx.Response(status_code))

    with pytest.raises(expected_error):
        fetch_metadata(VIDEO_ID, timeout_seconds=TIMEOUT)

    assert len(seen) == 1


def test_fetch_metadata_retries_server_errors_then_gives_up(
    mock_oembed: Callable[[OEmbedHandler], list[httpx.Request]],
) -> None:
    """A server error is retried up to the attempt limit, then reported as unreachable."""
    seen = mock_oembed(lambda request: httpx.Response(503))

    with pytest.raises(YouTubeUnreachableError) as error:
        fetch_metadata(VIDEO_ID, timeout_seconds=TIMEOUT)

    assert len(seen) == youtube.MAX_ATTEMPTS
    # The original HTTP error is kept as the cause for the logs.
    assert isinstance(error.value.__cause__, httpx.HTTPStatusError)


def test_fetch_metadata_recovers_when_a_retry_succeeds(
    mock_oembed: Callable[[OEmbedHandler], list[httpx.Request]],
) -> None:
    """A temporary failure followed by success returns the metadata."""
    responses = iter([httpx.Response(503), httpx.Response(200, json=OEMBED_BODY)])
    seen = mock_oembed(lambda request: next(responses))

    metadata = fetch_metadata(VIDEO_ID, timeout_seconds=TIMEOUT)

    assert metadata.title == "Video title"
    assert len(seen) == 2


def test_fetch_metadata_retries_timeouts(
    mock_oembed: Callable[[OEmbedHandler], list[httpx.Request]],
) -> None:
    """Network timeouts are retried and end as unreachable, with the timeout as the cause."""

    def time_out(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("timed out", request=request)

    seen = mock_oembed(time_out)

    with pytest.raises(YouTubeUnreachableError) as error:
        fetch_metadata(VIDEO_ID, timeout_seconds=TIMEOUT)

    assert len(seen) == youtube.MAX_ATTEMPTS
    assert isinstance(error.value.__cause__, httpx.ConnectTimeout)


@pytest.mark.parametrize(
    "response",
    [
        # An HTML page instead of JSON.
        httpx.Response(200, text="<html>error</html>"),
        # JSON without the required title field.
        httpx.Response(200, json={"author_name": "Channel name"}),
        # JSON that isn't an object at all.
        httpx.Response(200, json=["unexpected"]),
    ],
)
def test_fetch_metadata_rejects_unexpected_response_body(
    mock_oembed: Callable[[OEmbedHandler], list[httpx.Request]],
    response: httpx.Response,
) -> None:
    """A 200 response with the wrong shape is treated as a failure, not passed on."""
    mock_oembed(lambda request: response)

    with pytest.raises(YouTubeUnreachableError):
        fetch_metadata(VIDEO_ID, timeout_seconds=TIMEOUT)


# Transcript


@dataclass
class FakeLanguage:
    """A language a caption track can be translated into."""

    language_code: str


@dataclass
class FakeTrack:
    """Stands in for the library's caption track: fetch() and translate() without a network."""

    language_code: str
    is_generated: bool = False
    translation_languages: list[FakeLanguage] = field(default_factory=list)
    texts: tuple[str, ...] = ("Hello", "world")

    def fetch(self) -> FetchedTranscript:
        snippets = [
            FetchedTranscriptSnippet(text=text, start=float(index), duration=1.0)
            for index, text in enumerate(self.texts)
        ]
        return FetchedTranscript(
            snippets=snippets,
            video_id=VIDEO_ID,
            language=self.language_code,
            language_code=self.language_code,
            is_generated=self.is_generated,
        )

    def translate(self, language_code: str) -> "FakeTrack":
        # Like the real library, a translated track counts as generated.
        return FakeTrack(language_code=language_code, is_generated=True, texts=self.texts)


# Each outcome is either the tracks a video has, or the error the library raises.
Outcome = list[FakeTrack] | Exception


@pytest.fixture
def mock_transcript_api(
    monkeypatch: pytest.MonkeyPatch,
) -> Callable[..., list[requests.Session]]:
    """Replace the library's client with a fake that returns preset outcomes.

    Each attempt uses the next outcome; the last one repeats. Returns the list of HTTP sessions
    the service passed in, one per attempt.
    """

    def install(*outcomes: Outcome) -> list[requests.Session]:
        sessions: list[requests.Session] = []
        remaining = list(outcomes)

        class FakeTranscriptApi:
            def __init__(self, http_client: requests.Session) -> None:
                sessions.append(http_client)

            def list(self, video_id: str) -> list[FakeTrack]:
                outcome = remaining.pop(0) if len(remaining) > 1 else remaining[0]
                if isinstance(outcome, Exception):
                    raise outcome
                return outcome

        monkeypatch.setattr(youtube, "YouTubeTranscriptApi", FakeTranscriptApi)
        return sessions

    return install


def test_fetch_transcript_prefers_human_written_english(
    mock_transcript_api: Callable[..., list[requests.Session]],
) -> None:
    """Human-written English wins over other languages and over auto-generated English."""
    # The library lists human-written tracks before generated ones; the fake keeps that order.
    mock_transcript_api(
        [
            FakeTrack("es"),
            FakeTrack("en-GB", texts=("Human", "captions")),
            FakeTrack("en", is_generated=True, texts=("Auto", "captions")),
        ]
    )

    transcript = fetch_transcript(VIDEO_ID, timeout_seconds=TIMEOUT)

    assert transcript.language_code == "en-GB"
    assert transcript.is_generated is False
    assert transcript.translated_from is None
    assert transcript.text == "Human captions"


def test_fetch_transcript_uses_generated_english_before_translating(
    mock_transcript_api: Callable[..., list[requests.Session]],
) -> None:
    """Auto-generated English is preferred over translating a human-written track."""
    mock_transcript_api(
        [
            FakeTrack("es", translation_languages=[FakeLanguage("en")]),
            FakeTrack("en", is_generated=True),
        ]
    )

    transcript = fetch_transcript(VIDEO_ID, timeout_seconds=TIMEOUT)

    assert transcript.language_code == "en"
    assert transcript.translated_from is None


def test_fetch_transcript_falls_back_to_youtube_translation(
    mock_transcript_api: Callable[..., list[requests.Session]],
) -> None:
    """With no English track, YouTube's translation is used and the source language recorded."""
    mock_transcript_api(
        [
            FakeTrack("de"),
            FakeTrack("hi", translation_languages=[FakeLanguage("fr"), FakeLanguage("en")]),
        ]
    )

    transcript = fetch_transcript(VIDEO_ID, timeout_seconds=TIMEOUT)

    assert transcript.language_code == "en"
    assert transcript.translated_from == "hi"
    assert transcript.is_generated is True


def test_fetch_transcript_falls_back_to_the_original_language(
    mock_transcript_api: Callable[..., list[requests.Session]],
) -> None:
    """With no English and nothing YouTube can translate, the original captions are used as is."""
    mock_transcript_api(
        [
            FakeTrack("de", translation_languages=[FakeLanguage("fr")]),
            FakeTrack("hi", is_generated=True),
        ]
    )

    transcript = fetch_transcript(VIDEO_ID, timeout_seconds=TIMEOUT)

    # The first listed track wins; it isn't marked as translated because nothing translated it.
    assert transcript.language_code == "de"
    assert transcript.translated_from is None


def test_fetch_transcript_with_no_tracks_fails(
    mock_transcript_api: Callable[..., list[requests.Session]],
) -> None:
    """A video with no caption tracks at all is a clear, non-retried error."""
    sessions = mock_transcript_api([])

    with pytest.raises(TranscriptUnavailableError):
        fetch_transcript(VIDEO_ID, timeout_seconds=TIMEOUT)

    assert len(sessions) == 1


def test_fetch_transcript_cleans_caption_text(
    mock_transcript_api: Callable[..., list[requests.Session]],
) -> None:
    """Line breaks inside captions become spaces, and blank captions are dropped."""
    mock_transcript_api([FakeTrack("en", texts=("Hello\nthere", "   ", "  world  "))])

    transcript = fetch_transcript(VIDEO_ID, timeout_seconds=TIMEOUT)

    assert [segment.text for segment in transcript.segments] == ["Hello there", "world"]
    assert transcript.text == "Hello there world"


def test_fetch_transcript_with_only_blank_captions_fails(
    mock_transcript_api: Callable[..., list[requests.Session]],
) -> None:
    """A transcript whose captions are all blank is reported as unavailable."""
    mock_transcript_api([FakeTrack("en", texts=("", "  \n "))])

    with pytest.raises(TranscriptUnavailableError):
        fetch_transcript(VIDEO_ID, timeout_seconds=TIMEOUT)


@pytest.mark.parametrize(
    ("library_error", "expected_error"),
    [
        (RequestBlocked(VIDEO_ID), YouTubeBlockedError),
        (IpBlocked(VIDEO_ID), YouTubeBlockedError),
        (PoTokenRequired(VIDEO_ID), YouTubeBlockedError),
        (VideoUnavailable(VIDEO_ID), VideoUnavailableError),
        (AgeRestricted(VIDEO_ID), VideoUnavailableError),
        (TranscriptsDisabled(VIDEO_ID), TranscriptUnavailableError),
        (NotTranslatable(VIDEO_ID), TranscriptUnavailableError),
    ],
)
def test_fetch_transcript_maps_permanent_errors_without_retrying(
    mock_transcript_api: Callable[..., list[requests.Session]],
    library_error: Exception,
    expected_error: type[Yt2BlogError],
) -> None:
    """Library errors that won't fix themselves become our errors after a single attempt."""
    sessions = mock_transcript_api(library_error)

    with pytest.raises(expected_error) as error:
        fetch_transcript(VIDEO_ID, timeout_seconds=TIMEOUT)

    assert len(sessions) == 1
    assert error.value.__cause__ is library_error


@pytest.mark.parametrize(
    "library_error",
    [
        YouTubeRequestFailed(VIDEO_ID, requests.HTTPError("503 Server Error")),
        # Timeouts and connection failures come straight from requests, unwrapped.
        requests.Timeout("read timed out"),
        requests.ConnectionError("connection reset"),
        # A library failure without a specific mapping, e.g. YouTube changed its page format.
        YouTubeDataUnparsable(VIDEO_ID),
    ],
)
def test_fetch_transcript_retries_transient_errors_then_gives_up(
    mock_transcript_api: Callable[..., list[requests.Session]],
    library_error: Exception,
) -> None:
    """Temporary failures are retried up to the attempt limit, then reported as unreachable."""
    sessions = mock_transcript_api(library_error)

    with pytest.raises(YouTubeUnreachableError) as error:
        fetch_transcript(VIDEO_ID, timeout_seconds=TIMEOUT)

    assert len(sessions) == youtube.MAX_ATTEMPTS
    assert error.value.__cause__ is library_error


def test_fetch_transcript_recovers_when_a_retry_succeeds(
    mock_transcript_api: Callable[..., list[requests.Session]],
) -> None:
    """A temporary failure followed by success returns the transcript."""
    sessions = mock_transcript_api(requests.ConnectionError("connection reset"), [FakeTrack("en")])

    transcript = fetch_transcript(VIDEO_ID, timeout_seconds=TIMEOUT)

    assert transcript.text == "Hello world"
    assert len(sessions) == 2


def test_fetch_transcript_gives_the_library_a_session_with_our_timeout(
    mock_transcript_api: Callable[..., list[requests.Session]],
) -> None:
    """The library receives our timeout-enforcing session rather than creating its own."""
    sessions = mock_transcript_api([FakeTrack("en")])

    fetch_transcript(VIDEO_ID, timeout_seconds=TIMEOUT)

    assert isinstance(sessions[0], youtube._TimeoutSession)


@pytest.fixture
def supadata_calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Replace the Supadata client with a fake; returns the video IDs it was asked for."""
    calls: list[str] = []
    fallback = Transcript(
        video_id=VIDEO_ID,
        language_code="en",
        is_generated=True,
        segments=(TranscriptSegment(text="From Supadata", start=0.0, duration=1.0),),
    )

    def fake_fetch(video_id: str, *, api_key: SecretStr) -> Transcript:
        calls.append(video_id)
        return fallback

    monkeypatch.setattr(youtube.supadata, "fetch_transcript", fake_fetch)
    return calls


# YouTube refuses cloud servers either with a block or with HTTP errors that persist after retries.
REFUSALS = [
    (RequestBlocked(VIDEO_ID), YouTubeBlockedError),
    (YouTubeRequestFailed(VIDEO_ID, requests.HTTPError("403 Forbidden")), YouTubeUnreachableError),
]


@pytest.mark.parametrize(("library_error", "app_error"), REFUSALS)
def test_refused_transcript_comes_from_supadata_when_configured(
    mock_transcript_api: Callable[..., list[requests.Session]],
    supadata_calls: list[str],
    library_error: Exception,
    app_error: type[Yt2BlogError],
) -> None:
    mock_transcript_api(library_error)

    transcript = fetch_transcript(VIDEO_ID, timeout_seconds=TIMEOUT, supadata_api_key=SUPADATA_KEY)

    assert transcript.text == "From Supadata"
    assert supadata_calls == [VIDEO_ID]


@pytest.mark.parametrize(("library_error", "app_error"), REFUSALS)
def test_refused_transcript_fails_without_a_supadata_key(
    mock_transcript_api: Callable[..., list[requests.Session]],
    supadata_calls: list[str],
    library_error: Exception,
    app_error: type[Yt2BlogError],
) -> None:
    mock_transcript_api(library_error)

    with pytest.raises(app_error):
        fetch_transcript(VIDEO_ID, timeout_seconds=TIMEOUT)

    assert supadata_calls == []


@pytest.mark.parametrize(
    "outcome",
    [[FakeTrack("en")], TranscriptsDisabled(VIDEO_ID), VideoUnavailable(VIDEO_ID)],
)
def test_supadata_is_not_used_when_youtube_answers(
    mock_transcript_api: Callable[..., list[requests.Session]],
    supadata_calls: list[str],
    outcome: Outcome,
) -> None:
    mock_transcript_api(outcome)

    with suppress(Yt2BlogError):
        fetch_transcript(VIDEO_ID, timeout_seconds=TIMEOUT, supadata_api_key=SUPADATA_KEY)

    assert supadata_calls == []


def test_timeout_session_applies_default_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every request gets our timeout unless the caller sets one explicitly."""
    timeouts: list[Any] = []

    # Replace the real network call; record the timeout it would have used.
    def fake_request(self: requests.Session, method: str, url: str, **kwargs: Any) -> Any:
        timeouts.append(kwargs.get("timeout"))
        return requests.Response()

    monkeypatch.setattr(requests.Session, "request", fake_request)

    with youtube._TimeoutSession(TIMEOUT) as session:
        session.get("https://www.youtube.com")
        session.get("https://www.youtube.com", timeout=1.0)

    assert timeouts == [TIMEOUT, 1.0]
