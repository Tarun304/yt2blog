"""Jobs stored in Postgres, so they survive restarts and redeploys."""

from typing import Self

from loguru import logger
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from yt2blog.api.schemas import Job, JobStatus

# Shown to the user for a job that was cut off by a restart.
INTERRUPTED_ERROR = "The service restarted before this post was finished. Please try again."

# The whole job is one JSON document: the Job model already converts to and from JSON.
_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    data JSONB NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
)
"""

_SAVE_JOB = """
INSERT INTO jobs (job_id, data) VALUES (%s, %s)
ON CONFLICT (job_id) DO UPDATE SET data = EXCLUDED.data, updated_at = now()
"""

_GET_JOB = "SELECT data FROM jobs WHERE job_id = %s"

_FAIL_UNFINISHED_JOBS = """
UPDATE jobs
SET data = data || jsonb_build_object('status', %s::text, 'step', NULL, 'error', %s::text),
    updated_at = now()
WHERE data->>'status' = ANY(%s)
"""


class PostgresJobStore:
    """Jobs in a Postgres table, shared by every process that connects to it."""

    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

    @classmethod
    def connect(cls, url: str) -> Self:
        """Open a connection pool, create the table if needed and fail interrupted jobs."""
        pool = ConnectionPool(
            url,
            # No connection is held while idle, so a serverless database can scale to zero.
            min_size=0,
            max_size=4,
            max_idle=60,
            # Replaces connections the server closed while they sat in the pool.
            check=ConnectionPool.check_connection,
            kwargs={"connect_timeout": 10},
            open=True,
        )
        store = cls(pool)
        try:
            with pool.connection() as conn:
                conn.execute(_CREATE_TABLE)
            store.fail_unfinished_jobs()
        except Exception:
            pool.close()
            raise
        return store

    def save(self, job: Job) -> None:
        with self._pool.connection() as conn:
            conn.execute(_SAVE_JOB, (job.job_id, Jsonb(job.model_dump(mode="json"))))

    def get(self, job_id: str) -> Job | None:
        with self._pool.connection() as conn:
            row = conn.execute(_GET_JOB, (job_id,)).fetchone()
        return None if row is None else Job.model_validate(row[0])

    def fail_unfinished_jobs(self) -> int:
        """Mark queued and running jobs as failed, and return how many there were.

        Called at startup: jobs run inside the API process, so any job still unfinished
        was cut off when the previous process stopped and will never complete.
        """
        unfinished = [JobStatus.QUEUED.value, JobStatus.RUNNING.value]
        with self._pool.connection() as conn:
            cursor = conn.execute(
                _FAIL_UNFINISHED_JOBS, (JobStatus.FAILED.value, INTERRUPTED_ERROR, unfinished)
            )
        if cursor.rowcount:
            logger.warning("Marked {} interrupted job(s) as failed", cursor.rowcount)
        return cursor.rowcount

    def close(self) -> None:
        """Close every connection in the pool."""
        self._pool.close()
