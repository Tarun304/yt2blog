"""Background jobs: run the pipeline off the request thread and keep track of each job."""

import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Protocol
from uuid import uuid4

from loguru import logger

from yt2blog.api.schemas import Job, JobStatus, JobStep
from yt2blog.errors import Yt2BlogError
from yt2blog.pipeline.graph import ASSEMBLE, INGEST_VIDEO, PLAN_POST, TOOLS, BlogGraph
from yt2blog.pipeline.state import PipelineContext
from yt2blog.schemas.blog import BlogPost

# The step a job moves on to when a node finishes. Other nodes don't change the step.
_NEXT_STEP = {
    INGEST_VIDEO: JobStep.RESEARCHING,
    TOOLS: JobStep.PLANNING,
    PLAN_POST: JobStep.WRITING,
}


class JobStore(Protocol):
    """Where jobs are kept. Saving a job replaces any earlier version with the same ID."""

    def save(self, job: Job) -> None: ...

    def get(self, job_id: str) -> Job | None: ...

    def close(self) -> None: ...


class InMemoryJobStore:
    """Jobs in a dict: lost on restart and visible to this process only."""

    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        # Job threads write while request handlers read.
        self._lock = threading.Lock()

    def save(self, job: Job) -> None:
        with self._lock:
            self._jobs[job.job_id] = job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def close(self) -> None:
        """Nothing to release."""


class JobRunner:
    """Runs pipeline jobs in background threads, a few at a time, and records their progress."""

    def __init__(
        self,
        graph: BlogGraph,
        context: PipelineContext,
        store: JobStore,
        max_concurrent_jobs: int,
    ) -> None:
        self._graph = graph
        self._context = context
        self._store = store
        # Jobs beyond the limit wait in the executor's queue, with status "queued".
        self._executor = ThreadPoolExecutor(
            max_workers=max_concurrent_jobs, thread_name_prefix="job"
        )

    def submit(self, video_url: str) -> Job:
        """Queue a job for the video and return it straight away."""
        job = Job(job_id=uuid4().hex, status=JobStatus.QUEUED)
        self._store.save(job)
        # Logged before submitting: a free thread can start the job, and log, straight away.
        logger.info("Queued job {} for {}", job.job_id, video_url)
        self._executor.submit(self._run, job, video_url)
        return job

    def get(self, job_id: str) -> Job | None:
        """Return the job's latest state, or None if the ID is unknown."""
        return self._store.get(job_id)

    def shutdown(self) -> None:
        """Stop starting jobs and close the store.

        Queued jobs are dropped. Running jobs are cut off with the process; a persistent
        store marks them as failed at the next startup.
        """
        self._executor.shutdown(wait=False, cancel_futures=True)
        self._store.close()

    def _run(self, job: Job, video_url: str) -> None:
        # Every log line from this job, including the pipeline's, carries its ID.
        with logger.contextualize(job_id=job.job_id):
            logger.info("Started job {}", job.job_id)
            job = self._save(job, status=JobStatus.RUNNING, step=JobStep.FETCHING_VIDEO)
            try:
                post = self._run_pipeline(job, video_url)
            except Yt2BlogError as exc:
                logger.warning("Job {} failed: {}", job.job_id, exc)
                self._save(job, status=JobStatus.FAILED, step=None, error=str(exc))
            except Exception:  # noqa: BLE001
                # A bug rather than an expected failure. Without this the thread would die
                # silently and the job would stay "running" forever. Details go to the logs only.
                logger.exception("Job {} crashed", job.job_id)
                self._save(
                    job, status=JobStatus.FAILED, step=None, error=Yt2BlogError.default_message
                )
            else:
                logger.info("Finished job {}", job.job_id)
                self._save(job, status=JobStatus.SUCCEEDED, step=None, result=post)

    def _run_pipeline(self, job: Job, video_url: str) -> BlogPost:
        """Run the graph, updating the job's step as nodes finish, and return the post."""
        post: BlogPost | None = None
        updates = self._graph.stream(
            {"video_url": video_url}, context=self._context, stream_mode="updates"
        )
        # Each update is {node name: what the node returned}, sent when the node finishes.
        for update in updates:
            for node, output in update.items():
                if node in _NEXT_STEP:
                    job = self._save(job, step=_NEXT_STEP[node])
                if node == ASSEMBLE:
                    post = output["post"]
        if post is None:
            raise RuntimeError("The pipeline finished without producing a post.")
        return post

    def _save(self, job: Job, **changes: Any) -> Job:
        """Store a copy of the job with the changes applied, and return it."""
        updated = job.model_copy(update=changes)
        self._store.save(updated)
        return updated
