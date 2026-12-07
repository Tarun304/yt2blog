"""HTTP client for the backend job API (/api/v1).

The dataclasses mirror the backend's response models; the two projects don't share code.
"""

from dataclasses import dataclass
from typing import Any, Literal

import httpx

JobStatus = Literal["queued", "running", "succeeded", "failed"]
FINISHED_STATUSES: frozenset[str] = frozenset({"succeeded", "failed"})

# Requests only create or read jobs, so they return quickly; generation runs in the backend.
REQUEST_TIMEOUT_SECONDS = 10.0

_UNREACHABLE = "Can't reach the blog service right now. Try again in a moment."
_UNEXPECTED = "The blog service returned an unexpected response. Try again in a moment."
_JOB_NOT_FOUND = "This job no longer exists. Start a new one."
# FastAPI adds this prefix to messages from our request validators.
_VALIDATION_PREFIX = "Value error, "


class BackendError(Exception):
    """A failed call to the backend, with a message that is safe to show to the user."""


@dataclass(frozen=True)
class SeoMetadata:
    title: str
    meta_description: str
    slug: str
    keywords: list[str]


@dataclass(frozen=True)
class BlogPost:
    markdown: str
    seo: SeoMetadata


@dataclass(frozen=True)
class Job:
    job_id: str
    status: JobStatus
    step: str | None
    error: str | None
    result: BlogPost | None

    @property
    def is_finished(self) -> bool:
        return self.status in FINISHED_STATUSES


class BackendClient:
    """Client for the job endpoints. Reuse one instance so connections are pooled."""

    def __init__(self, base_url: str, transport: httpx.BaseTransport | None = None) -> None:
        # `transport` lets tests replace the network with httpx.MockTransport.
        self._http = httpx.Client(
            base_url=base_url, timeout=REQUEST_TIMEOUT_SECONDS, transport=transport
        )

    def create_job(self, video_url: str) -> str:
        """Start generating a post for the video and return the job ID."""
        response = self._send("POST", "/api/v1/jobs", json={"video_url": video_url})
        if response.status_code == httpx.codes.UNPROCESSABLE_ENTITY:
            raise BackendError(_validation_message(response))
        data = _json_or_error(response)
        try:
            job_id: str = data["job_id"]
        except (KeyError, TypeError) as exc:
            raise BackendError(_UNEXPECTED) from exc
        return job_id

    def get_job(self, job_id: str) -> Job:
        """Return the job's current status, step and, once it has succeeded, the post."""
        response = self._send("GET", f"/api/v1/jobs/{job_id}")
        if response.status_code == httpx.codes.NOT_FOUND:
            raise BackendError(_JOB_NOT_FOUND)
        data = _json_or_error(response)
        try:
            return _parse_job(data)
        except (KeyError, TypeError) as exc:
            raise BackendError(_UNEXPECTED) from exc

    def _send(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        try:
            return self._http.request(method, path, **kwargs)
        except httpx.TransportError as exc:
            # Backend down, wrong URL, or no answer within the timeout.
            raise BackendError(_UNREACHABLE) from exc


def _json_or_error(response: httpx.Response) -> Any:
    """The response body as JSON, or BackendError if the request didn't succeed."""
    if response.is_error:
        raise BackendError(_UNEXPECTED)
    try:
        return response.json()
    except ValueError as exc:
        raise BackendError(_UNEXPECTED) from exc


def _validation_message(response: httpx.Response) -> str:
    """The first reason FastAPI gave for rejecting the request."""
    try:
        message: str = response.json()["detail"][0]["msg"]
    except (ValueError, KeyError, IndexError, TypeError):
        return "Please check the video URL."
    return message.removeprefix(_VALIDATION_PREFIX)


def _parse_job(data: dict[str, Any]) -> Job:
    result = data["result"]
    post = None
    if result is not None:
        seo = result["seo"]
        post = BlogPost(
            markdown=result["markdown"],
            seo=SeoMetadata(
                title=seo["title"],
                meta_description=seo["meta_description"],
                slug=seo["slug"],
                keywords=list(seo["keywords"]),
            ),
        )
    return Job(
        job_id=data["job_id"],
        status=data["status"],
        step=data["step"],
        error=data["error"],
        result=post,
    )
