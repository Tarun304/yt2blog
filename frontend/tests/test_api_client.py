"""Tests for the backend API client. httpx.MockTransport replaces the network."""

import json
from collections.abc import Callable

import httpx
import pytest

from yt2blog_ui.api_client import BackendClient, BackendError, BlogPost, Job, SeoMetadata

BASE_URL = "http://backend.test"

POST_JSON = {
    "markdown": "# A post\n\nBody.\n",
    "seo": {
        "title": "A post",
        "meta_description": "About it.",
        "slug": "a-post",
        "keywords": ["post", "example"],
    },
}


def client_for(handler: Callable[[httpx.Request], httpx.Response]) -> BackendClient:
    """A client whose requests are answered by `handler` instead of a server."""
    return BackendClient(BASE_URL, transport=httpx.MockTransport(handler))


def job_json(**changes: object) -> dict[str, object]:
    """A running job as the backend returns it, with any fields replaced."""
    job: dict[str, object] = {
        "job_id": "job-1",
        "status": "running",
        "step": "planning",
        "error": None,
        "result": None,
    }
    return job | changes


def test_create_job_posts_the_url_and_returns_the_id() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(202, json={"job_id": "job-1"})

    assert client_for(handler).create_job("some-video") == "job-1"
    assert requests[0].method == "POST"
    assert requests[0].url == f"{BASE_URL}/api/v1/jobs"
    assert json.loads(requests[0].content) == {"video_url": "some-video"}


def test_create_job_shows_the_validation_message() -> None:
    # FastAPI's 422 body; the "Value error, " prefix is removed for the user.
    body = {"detail": [{"msg": "Value error, This doesn't look like a valid YouTube video URL."}]}
    client = client_for(lambda request: httpx.Response(422, json=body))

    with pytest.raises(BackendError, match=r"^This doesn't look like a valid YouTube video URL\.$"):
        client.create_job("not a video")


def test_create_job_falls_back_when_the_422_body_is_unreadable() -> None:
    client = client_for(lambda request: httpx.Response(422, text="not json"))

    with pytest.raises(BackendError, match="check the video URL"):
        client.create_job("not a video")


def test_get_job_returns_a_running_job() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=job_json())

    job = client_for(handler).get_job("job-1")

    assert requests[0].url == f"{BASE_URL}/api/v1/jobs/job-1"
    assert job == Job(job_id="job-1", status="running", step="planning", error=None, result=None)
    assert not job.is_finished


def test_get_job_returns_the_finished_post() -> None:
    body = job_json(status="succeeded", step=None, result=POST_JSON)
    job = client_for(lambda request: httpx.Response(200, json=body)).get_job("job-1")

    assert job.is_finished
    assert job.result == BlogPost(
        markdown="# A post\n\nBody.\n",
        seo=SeoMetadata(
            title="A post",
            meta_description="About it.",
            slug="a-post",
            keywords=["post", "example"],
        ),
    )


def test_get_job_returns_the_failure_message() -> None:
    body = job_json(status="failed", step=None, error="This video has no transcript available.")
    job = client_for(lambda request: httpx.Response(200, json=body)).get_job("job-1")

    assert job.is_finished
    assert job.error == "This video has no transcript available."


def test_unknown_job_says_it_no_longer_exists() -> None:
    client = client_for(lambda request: httpx.Response(404, json={"detail": "Job not found."}))

    with pytest.raises(BackendError, match="no longer exists"):
        client.get_job("job-1")


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(500, text="Internal Server Error"),
        httpx.Response(200, text="not json"),
        # Valid JSON that doesn't match the contract.
        httpx.Response(200, json={"unexpected": True}),
    ],
    ids=["server-error", "not-json", "wrong-shape"],
)
def test_bad_responses_raise_a_readable_error(response: httpx.Response) -> None:
    client = client_for(lambda request: response)

    with pytest.raises(BackendError, match="unexpected response"):
        client.get_job("job-1")


@pytest.mark.parametrize(
    "error",
    [httpx.ConnectError("connection refused"), httpx.ReadTimeout("timed out")],
    ids=["backend-down", "timeout"],
)
def test_network_failures_say_the_service_is_unreachable(error: httpx.TransportError) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise error

    with pytest.raises(BackendError, match="Can't reach the blog service"):
        client_for(handler).create_job("some-video")
