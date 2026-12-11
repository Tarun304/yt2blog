"""Tests for the job API. The pipeline graph is faked; nothing touches the network or an LLM."""

import threading
import time
from collections.abc import Iterator
from typing import Any, cast

import pytest
from fastapi.testclient import TestClient

from yt2blog.api.app import build_store, create_app
from yt2blog.api.jobs import InMemoryJobStore, JobRunner, JobStore
from yt2blog.api.schemas import Job, JobStatus, JobStep
from yt2blog.config import Settings
from yt2blog.errors import GenerationError, Yt2BlogError
from yt2blog.pipeline.graph import BlogGraph
from yt2blog.pipeline.state import PipelineContext
from yt2blog.schemas.blog import BlogPost, SeoMetadata

# Made up, but in the valid 11-character format.
VIDEO_ID = "abcDEF12345"
TIMEOUT = 5.0
FINISHED = {JobStatus.SUCCEEDED, JobStatus.FAILED}

POST = BlogPost(
    markdown="# A post\n\nBody.\n",
    seo=SeoMetadata(title="A post", meta_description="About it.", slug="a-post", keywords=["post"]),
)


class FakeGraph:
    """Stands in for the compiled graph: yields one update per node, as graph.stream does."""

    def __init__(self, error: Exception | None = None, gate: threading.Event | None = None) -> None:
        self.error = error
        # When set, each run waits here until the test releases it.
        self.gate = gate
        self.video_urls: list[str] = []

    def stream(self, inputs: dict[str, Any], *, context: Any, stream_mode: str) -> Iterator[Any]:
        self.video_urls.append(inputs["video_url"])
        if self.gate is not None:
            self.gate.wait(TIMEOUT)
        yield {"ingest_video": {}}
        yield {"research": {}}
        yield {"tools": {}}
        if self.error is not None:
            raise self.error
        yield {"plan_post": {}}
        yield {"write_post": {}}
        yield {"assemble": {"post": POST}}


class RecordingStore(InMemoryJobStore):
    """Keeps every saved version of every job, so tests can check the order of updates."""

    def __init__(self) -> None:
        super().__init__()
        self.history: list[Job] = []
        self.closed = False

    def save(self, job: Job) -> None:
        self.history.append(job)
        super().save(job)

    def close(self) -> None:
        self.closed = True


def make_client(
    graph: FakeGraph, store: JobStore | None = None, max_concurrent_jobs: int = 1
) -> TestClient:
    """An API client whose runner uses the fake graph. The fake ignores the context."""
    runner = JobRunner(
        cast(BlogGraph, graph),
        cast(PipelineContext, None),
        store or InMemoryJobStore(),
        max_concurrent_jobs,
    )
    return TestClient(create_app(lambda: runner))


def create_job(client: TestClient, video_url: str = VIDEO_ID) -> str:
    response = client.post("/api/v1/jobs", json={"video_url": video_url})
    assert response.status_code == 202
    job_id: str = response.json()["job_id"]
    return job_id


def wait_for_status(client: TestClient, job_id: str, statuses: set[JobStatus]) -> dict[str, Any]:
    """Poll the job like the frontend does until it reaches one of the statuses."""
    deadline = time.monotonic() + TIMEOUT
    while time.monotonic() < deadline:
        job: dict[str, Any] = client.get(f"/api/v1/jobs/{job_id}").json()
        if job["status"] in statuses:
            return job
        time.sleep(0.01)
    raise AssertionError(f"Job {job_id} never reached {statuses}")


def test_health_check() -> None:
    with make_client(FakeGraph()) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_job_succeeds_with_the_post() -> None:
    graph = FakeGraph()
    with make_client(graph) as client:
        job_id = create_job(client, f"  https://youtu.be/{VIDEO_ID}  ")
        job = wait_for_status(client, job_id, FINISHED)

    assert job == {
        "job_id": job_id,
        "status": "succeeded",
        "step": None,
        "error": None,
        "result": POST.model_dump(mode="json"),
    }
    # The URL reaches the pipeline with surrounding spaces removed.
    assert graph.video_urls == [f"https://youtu.be/{VIDEO_ID}"]


def test_job_reports_each_step_in_order() -> None:
    store = RecordingStore()
    with make_client(FakeGraph(), store) as client:
        job_id = create_job(client)
        wait_for_status(client, job_id, FINISHED)

    assert [(job.status, job.step) for job in store.history] == [
        (JobStatus.QUEUED, None),
        (JobStatus.RUNNING, JobStep.FETCHING_VIDEO),
        (JobStatus.RUNNING, JobStep.RESEARCHING),
        (JobStatus.RUNNING, JobStep.PLANNING),
        (JobStatus.RUNNING, JobStep.WRITING),
        (JobStatus.SUCCEEDED, None),
    ]


def test_expected_failure_shows_its_message() -> None:
    error = GenerationError("Couldn't plan the blog post right now.")
    with make_client(FakeGraph(error=error)) as client:
        job = wait_for_status(client, create_job(client), FINISHED)

    assert job["status"] == "failed"
    assert job["error"] == "Couldn't plan the blog post right now."
    assert job["result"] is None
    assert job["step"] is None


def test_unexpected_failure_hides_its_details() -> None:
    # A bug, such as a KeyError, must not show internal details to the user.
    with make_client(FakeGraph(error=KeyError("internal detail"))) as client:
        job = wait_for_status(client, create_job(client), FINISHED)

    assert job["status"] == "failed"
    assert job["error"] == Yt2BlogError.default_message
    assert "internal detail" not in str(job)


def test_invalid_url_is_rejected_without_a_job() -> None:
    graph = FakeGraph()
    with make_client(graph) as client:
        response = client.post("/api/v1/jobs", json={"video_url": "https://example.com/video"})

    assert response.status_code == 422
    assert "valid YouTube video URL" in response.json()["detail"][0]["msg"]
    assert graph.video_urls == []


def test_missing_url_is_rejected() -> None:
    with make_client(FakeGraph()) as client:
        response = client.post("/api/v1/jobs", json={})

    assert response.status_code == 422


def test_unknown_job_is_not_found() -> None:
    with make_client(FakeGraph()) as client:
        response = client.get("/api/v1/jobs/does-not-exist")

    assert response.status_code == 404
    assert response.json() == {"detail": "Job not found."}


def test_jobs_beyond_the_limit_wait_in_the_queue() -> None:
    gate = threading.Event()
    with make_client(FakeGraph(gate=gate), max_concurrent_jobs=1) as client:
        first = create_job(client)
        second = create_job(client)

        # The first job holds the only slot, so the second one waits.
        wait_for_status(client, first, {JobStatus.RUNNING})
        assert client.get(f"/api/v1/jobs/{second}").json()["status"] == "queued"

        gate.set()
        assert wait_for_status(client, first, FINISHED)["status"] == "succeeded"
        assert wait_for_status(client, second, FINISHED)["status"] == "succeeded"


def test_app_shutdown_closes_the_store() -> None:
    store = RecordingStore()
    with make_client(FakeGraph(), store):
        assert store.closed is False

    assert store.closed is True


def test_jobs_are_kept_in_memory_without_a_database_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    settings = Settings(
        _env_file=None,
        llm_provider="google_genai",
        llm_model="test-model",
        gemini_api_key="test-gemini-key",
        tavily_api_key="test-tavily-key",
    )

    assert isinstance(build_store(settings), InMemoryJobStore)
