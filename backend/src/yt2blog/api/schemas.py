"""Request and response bodies of the job API: the contract the frontend relies on."""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator

from yt2blog.errors import InvalidVideoURLError
from yt2blog.schemas.blog import BlogPost
from yt2blog.services.youtube import parse_video_id


class JobStatus(StrEnum):
    """Where a job is in its life."""

    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class JobStep(StrEnum):
    """The pipeline step a running job is on, for progress in the UI."""

    FETCHING_VIDEO = "fetching_video"
    RESEARCHING = "researching"
    PLANNING = "planning"
    WRITING = "writing"


class JobRequest(BaseModel):
    """Body of POST /api/v1/jobs."""

    video_url: str = Field(description="A YouTube video URL or 11-character video ID.")

    @field_validator("video_url")
    @classmethod
    def _must_be_youtube_video(cls, value: str) -> str:
        # Reject bad input here (422) so it never becomes a job or costs an LLM call.
        try:
            parse_video_id(value)
        except InvalidVideoURLError as exc:
            raise ValueError(str(exc)) from exc
        return value.strip()


class JobCreated(BaseModel):
    """Response to POST /api/v1/jobs: the ID to poll with."""

    job_id: str


class Job(BaseModel):
    """Response to GET /api/v1/jobs/{job_id}: the job's status and, once done, its result."""

    model_config = ConfigDict(frozen=True)

    job_id: str
    status: JobStatus
    step: JobStep | None = Field(default=None, description="Set while the job is running.")
    error: str | None = Field(default=None, description="A user-safe message if the job failed.")
    result: BlogPost | None = Field(default=None, description="The post, once the job succeeded.")
