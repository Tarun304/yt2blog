"""Tests for the Postgres job store, run against a real database.

Skipped unless TEST_DATABASE_URL points to a disposable database: each test drops the jobs table.
To run them with a temporary local Postgres:

    docker run -d --name yt2blog-test-db -e POSTGRES_PASSWORD=test -p 55432:5432 postgres:17
    $env:TEST_DATABASE_URL = "postgresql://postgres:test@localhost:55432/postgres"
    uv run pytest tests/test_postgres_store.py
"""

import os
from collections.abc import Iterator

import psycopg
import pytest

from yt2blog.api.postgres_store import INTERRUPTED_ERROR, PostgresJobStore
from yt2blog.api.schemas import Job, JobStatus, JobStep
from yt2blog.schemas.blog import BlogPost, SeoMetadata

DATABASE_URL = os.environ.get("TEST_DATABASE_URL", "")

pytestmark = pytest.mark.skipif(not DATABASE_URL, reason="TEST_DATABASE_URL is not set")

POST = BlogPost(
    markdown="# A post\n\nBody.\n",
    seo=SeoMetadata(title="A post", meta_description="About it.", slug="a-post", keywords=["post"]),
)


@pytest.fixture
def store() -> Iterator[PostgresJobStore]:
    """A store on an empty jobs table."""
    with psycopg.connect(DATABASE_URL, autocommit=True) as conn:
        conn.execute("DROP TABLE IF EXISTS jobs")
    store = PostgresJobStore.connect(DATABASE_URL)
    yield store
    store.close()


def test_saved_job_is_read_back_unchanged(store: PostgresJobStore) -> None:
    job = Job(job_id="job-1", status=JobStatus.SUCCEEDED, result=POST)

    store.save(job)

    assert store.get("job-1") == job


def test_saving_again_replaces_the_job(store: PostgresJobStore) -> None:
    store.save(Job(job_id="job-1", status=JobStatus.QUEUED))
    store.save(Job(job_id="job-1", status=JobStatus.RUNNING, step=JobStep.WRITING))

    assert store.get("job-1") == Job(job_id="job-1", status=JobStatus.RUNNING, step=JobStep.WRITING)


def test_unknown_job_is_none(store: PostgresJobStore) -> None:
    assert store.get("does-not-exist") is None


def test_jobs_survive_reconnecting(store: PostgresJobStore) -> None:
    job = Job(job_id="job-1", status=JobStatus.SUCCEEDED, result=POST)
    store.save(job)
    store.close()

    reconnected = PostgresJobStore.connect(DATABASE_URL)
    try:
        assert reconnected.get("job-1") == job
    finally:
        reconnected.close()


def test_connecting_fails_jobs_left_unfinished(store: PostgresJobStore) -> None:
    store.save(Job(job_id="queued", status=JobStatus.QUEUED))
    store.save(Job(job_id="running", status=JobStatus.RUNNING, step=JobStep.PLANNING))
    succeeded = Job(job_id="succeeded", status=JobStatus.SUCCEEDED, result=POST)
    store.save(succeeded)
    store.close()

    reconnected = PostgresJobStore.connect(DATABASE_URL)
    try:
        for job_id in ("queued", "running"):
            assert reconnected.get(job_id) == Job(
                job_id=job_id, status=JobStatus.FAILED, error=INTERRUPTED_ERROR
            )
        assert reconnected.get("succeeded") == succeeded
    finally:
        reconnected.close()
