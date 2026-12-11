"""The FastAPI app: job routes and a health check.

Run locally with `uv run uvicorn yt2blog.api.app:app --reload --reload-dir src`, then open
http://127.0.0.1:8000/docs. `--reload-dir src` limits reloads to source changes.
"""

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, status
from loguru import logger

from yt2blog.api.jobs import InMemoryJobStore, JobRunner, JobStore
from yt2blog.api.postgres_store import PostgresJobStore
from yt2blog.api.schemas import Job, JobCreated, JobRequest
from yt2blog.config import Settings, get_settings
from yt2blog.logging_config import setup_logging
from yt2blog.pipeline.graph import build_graph
from yt2blog.pipeline.state import PipelineContext
from yt2blog.services.search import build_search_tool
from yt2blog.tracing import flush_traces, setup_tracing


def build_store(settings: Settings) -> JobStore:
    """Postgres when DATABASE_URL is set, otherwise memory."""
    if settings.database_url is None:
        logger.warning("DATABASE_URL is not set: jobs are kept in memory and lost on restart")
        return InMemoryJobStore()
    store = PostgresJobStore.connect(settings.database_url.get_secret_value())
    logger.info("Job store ready: Postgres")
    return store


def build_runner() -> JobRunner:
    """Load settings and build the graph, models, job store and runner, once per process."""
    settings = get_settings()
    setup_logging(settings)
    setup_tracing(settings)

    search = build_search_tool(settings)
    graph = build_graph(search)
    context = PipelineContext.from_settings(settings, search)
    # Connected last, so a configuration error elsewhere doesn't leave a pool open.
    store = build_store(settings)
    return JobRunner(graph, context, store, settings.max_concurrent_jobs)


def _get_runner(request: Request) -> JobRunner:
    runner: JobRunner = request.app.state.runner
    return runner


RunnerDep = Annotated[JobRunner, Depends(_get_runner)]

router = APIRouter(prefix="/api/v1", tags=["jobs"])


@router.post("/jobs", status_code=status.HTTP_202_ACCEPTED)
def create_job(body: JobRequest, runner: RunnerDep) -> JobCreated:
    """Start generating a blog post. Poll the returned job ID for progress and the result."""
    job = runner.submit(body.video_url)
    return JobCreated(job_id=job.job_id)


@router.get("/jobs/{job_id}")
def get_job(job_id: str, runner: RunnerDep) -> Job:
    """The job's status, current step, and the post once it has succeeded."""
    job = runner.get(job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.")
    return job


def create_app(runner_factory: Callable[[], JobRunner] = build_runner) -> FastAPI:
    """Create the app. Tests pass a factory that builds a runner with fake models."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Runs once at startup, before any request, and the part after `yield` once at shutdown.
        runner = runner_factory()
        app.state.runner = runner
        yield
        runner.shutdown()
        flush_traces()

    app = FastAPI(
        title="yt2blog", summary="Turn a YouTube video into a blog post.", lifespan=lifespan
    )
    app.include_router(router)

    @app.get("/health", tags=["health"])
    def health() -> dict[str, str]:
        """For the host's health check: the process is up and answering."""
        return {"status": "ok"}

    return app


app = create_app()
