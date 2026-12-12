"""Tests for the Supadata transcript client. HTTP is faked; no test touches the network."""

from collections.abc import Callable, Iterator
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from yt2blog.errors import (
    TranscriptServiceError,
    TranscriptUnavailableError,
    VideoUnavailableError,
    Yt2BlogError,
)
from yt2blog.services import supadata
from yt2blog.services.supadata import fetch_transcript

VIDEO_ID = "abcDEF12345"
API_KEY = SecretStr("test-supadata-key")

TRANSCRIPT_BODY = {
    "lang": "en",
    "availableLangs": ["en"],
    "content": [
        {"text": "Hello  and\nwelcome.", "offset": 1500, "duration": 2000, "lang": "en"},
        {"text": "   ", "offset": 3500, "duration": 500, "lang": "en"},
        {"text": "Today: hashing.", "offset": 4000, "duration": 2500, "lang": "en"},
    ],
    "source": "native",
}

Handler = Callable[[httpx.Request], httpx.Response]


@pytest.fixture
def mock_api(monkeypatch: pytest.MonkeyPatch) -> Callable[[Handler], list[httpx.Request]]:
    """Route Supadata requests to a handler; returns the list of requests it received."""
    real_client = httpx.Client
    monkeypatch.setattr(supadata, "JOB_POLL_INTERVAL_SECONDS", 0)

    def install(handler: Handler) -> list[httpx.Request]:
        seen: list[httpx.Request] = []

        def recording_handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return handler(request)

        def client_with_fake_transport(**kwargs: Any) -> httpx.Client:
            return real_client(transport=httpx.MockTransport(recording_handler), **kwargs)

        monkeypatch.setattr(supadata.httpx, "Client", client_with_fake_transport)
        return seen

    return install


def answer(*responses: httpx.Response) -> Handler:
    """A handler that returns the responses in order."""
    remaining: Iterator[httpx.Response] = iter(responses)
    return lambda request: next(remaining)


def test_returns_the_transcript_in_seconds(
    mock_api: Callable[[Handler], list[httpx.Request]],
) -> None:
    seen = mock_api(answer(httpx.Response(200, json=TRANSCRIPT_BODY)))

    transcript = fetch_transcript(VIDEO_ID, api_key=API_KEY)

    assert transcript.video_id == VIDEO_ID
    assert transcript.language_code == "en"
    assert transcript.is_generated is True
    assert [(s.text, s.start, s.duration) for s in transcript.segments] == [
        ("Hello and welcome.", 1.5, 2.0),
        ("Today: hashing.", 4.0, 2.5),
    ]
    request = seen[0]
    assert request.url.path == "/v1/transcript"
    assert request.url.params["url"] == f"https://www.youtube.com/watch?v={VIDEO_ID}"
    assert request.url.params["mode"] == "native"
    assert request.url.params["lang"] == "en"
    assert request.headers["x-api-key"] == "test-supadata-key"


def test_waits_for_a_transcript_job(mock_api: Callable[[Handler], list[httpx.Request]]) -> None:
    completed = {"status": "completed", **TRANSCRIPT_BODY}
    seen = mock_api(
        answer(
            httpx.Response(202, json={"jobId": "job-1"}),
            httpx.Response(200, json={"status": "active"}),
            httpx.Response(200, json=completed),
        )
    )

    transcript = fetch_transcript(VIDEO_ID, api_key=API_KEY)

    assert len(transcript.segments) == 2
    assert [request.url.path for request in seen] == [
        "/v1/transcript",
        "/v1/transcript/job-1",
        "/v1/transcript/job-1",
    ]


def test_failed_job_means_no_transcript(
    mock_api: Callable[[Handler], list[httpx.Request]],
) -> None:
    mock_api(
        answer(
            httpx.Response(202, json={"jobId": "job-1"}),
            httpx.Response(200, json={"status": "failed"}),
        )
    )

    with pytest.raises(TranscriptUnavailableError):
        fetch_transcript(VIDEO_ID, api_key=API_KEY)


def test_job_that_never_finishes_times_out(
    mock_api: Callable[[Handler], list[httpx.Request]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(supadata, "JOB_TIMEOUT_SECONDS", 0.05)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/transcript":
            return httpx.Response(202, json={"jobId": "job-1"})
        return httpx.Response(200, json={"status": "active"})

    mock_api(handler)

    with pytest.raises(TranscriptServiceError):
        fetch_transcript(VIDEO_ID, api_key=API_KEY)


@pytest.mark.parametrize(
    ("status_code", "expected"),
    [
        (206, TranscriptUnavailableError),
        (403, VideoUnavailableError),
        (404, VideoUnavailableError),
        (401, TranscriptServiceError),
        (402, TranscriptServiceError),
        (429, TranscriptServiceError),
        (500, TranscriptServiceError),
    ],
)
def test_maps_error_statuses(
    mock_api: Callable[[Handler], list[httpx.Request]],
    status_code: int,
    expected: type[Yt2BlogError],
) -> None:
    body = {"error": "some-error", "message": "Something failed", "details": ""}
    mock_api(answer(httpx.Response(status_code, json=body)))

    with pytest.raises(expected):
        fetch_transcript(VIDEO_ID, api_key=API_KEY)


def test_transcript_with_only_blank_chunks_fails(
    mock_api: Callable[[Handler], list[httpx.Request]],
) -> None:
    body = {**TRANSCRIPT_BODY, "content": [{"text": " ", "offset": 0, "duration": 1000}]}
    mock_api(answer(httpx.Response(200, json=body)))

    with pytest.raises(TranscriptUnavailableError):
        fetch_transcript(VIDEO_ID, api_key=API_KEY)


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, text="<html>not json</html>"),
        httpx.Response(200, json={"lang": "en"}),
        httpx.Response(202, json={"unexpected": "shape"}),
    ],
)
def test_unexpected_body_is_a_service_error(
    mock_api: Callable[[Handler], list[httpx.Request]], response: httpx.Response
) -> None:
    mock_api(answer(response))

    with pytest.raises(TranscriptServiceError):
        fetch_transcript(VIDEO_ID, api_key=API_KEY)


def test_connection_failure_is_a_service_error(
    mock_api: Callable[[Handler], list[httpx.Request]],
) -> None:
    def time_out(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("timed out", request=request)

    mock_api(time_out)

    with pytest.raises(TranscriptServiceError) as error:
        fetch_transcript(VIDEO_ID, api_key=API_KEY)

    assert isinstance(error.value.__cause__, httpx.ConnectTimeout)
