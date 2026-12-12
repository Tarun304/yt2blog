"""Transcripts from the Supadata API, used when YouTube blocks this server.

YouTube blocks most cloud hosts; Supadata fetches the captions from its own network and
returns them as timed chunks. API reference: https://docs.supadata.ai/get-transcript
"""

import time

import httpx
from loguru import logger
from pydantic import BaseModel, SecretStr, ValidationError

from yt2blog.errors import (
    TranscriptServiceError,
    TranscriptUnavailableError,
    VideoUnavailableError,
    Yt2BlogError,
)
from yt2blog.schemas.video import Transcript, TranscriptSegment

API_URL = "https://api.supadata.ai/v1"
TARGET_LANGUAGE = "en"
REQUEST_TIMEOUT_SECONDS = 30.0
# Long videos are processed as a job; checking on it is free.
JOB_TIMEOUT_SECONDS = 300.0
JOB_POLL_INTERVAL_SECONDS = 1.0


class _Chunk(BaseModel):
    text: str
    # Milliseconds from the start of the video.
    offset: float
    duration: float


class _TranscriptBody(BaseModel):
    content: list[_Chunk]
    lang: str


class _JobBody(BaseModel):
    status: str
    content: list[_Chunk] | None = None
    lang: str | None = None


def _status_error(response: httpx.Response) -> Yt2BlogError:
    """Map an unsuccessful Supadata response to the matching application error."""
    logger.warning("Supadata answered {}: {}", response.status_code, response.text[:200])
    if response.status_code == 206:
        return TranscriptUnavailableError()
    if response.status_code in (403, 404):
        return VideoUnavailableError()
    return TranscriptServiceError()


def _to_transcript(video_id: str, body: _TranscriptBody) -> Transcript:
    """Convert Supadata's chunks into our schema, dropping chunks with no text."""
    segments = []
    for chunk in body.content:
        text = " ".join(chunk.text.split())
        if text:
            segments.append(
                TranscriptSegment(
                    text=text, start=chunk.offset / 1000, duration=chunk.duration / 1000
                )
            )

    if not segments:
        raise TranscriptUnavailableError("This video's transcript is empty.")

    return Transcript(
        video_id=video_id,
        language_code=body.lang,
        # Supadata doesn't say who wrote the captions; assume automatic, the less reliable kind.
        is_generated=True,
        segments=tuple(segments),
    )


def _wait_for_job(client: httpx.Client, job_id: str) -> _TranscriptBody:
    """Poll a transcript job until it completes, fails or runs out of time."""
    deadline = time.monotonic() + JOB_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        time.sleep(JOB_POLL_INTERVAL_SECONDS)
        response = client.get(f"/transcript/{job_id}")
        if response.status_code != 200:
            raise _status_error(response)

        job = _JobBody.model_validate(response.json())
        if job.status == "completed" and job.content is not None and job.lang is not None:
            return _TranscriptBody(content=job.content, lang=job.lang)
        if job.status == "failed":
            raise TranscriptUnavailableError()

    raise TranscriptServiceError()


def fetch_transcript(video_id: str, *, api_key: SecretStr) -> Transcript:
    """Fetch the video's existing captions from Supadata, preferring English."""
    params = {
        "url": f"https://www.youtube.com/watch?v={video_id}",
        "lang": TARGET_LANGUAGE,
        # Existing captions only: AI-generated transcripts cost 2 credits per minute of video.
        "mode": "native",
    }

    try:
        with httpx.Client(
            base_url=API_URL,
            headers={"x-api-key": api_key.get_secret_value()},
            timeout=REQUEST_TIMEOUT_SECONDS,
        ) as client:
            response = client.get("/transcript", params=params)
            if response.status_code == 200:
                body = _TranscriptBody.model_validate(response.json())
            elif response.status_code == 202:
                body = _wait_for_job(client, response.json()["jobId"])
            else:
                raise _status_error(response)
    except httpx.TransportError as exc:
        raise TranscriptServiceError() from exc
    except (ValueError, KeyError, TypeError, ValidationError) as exc:
        # The body wasn't the JSON shape Supadata documents.
        raise TranscriptServiceError() from exc

    transcript = _to_transcript(video_id, body)
    logger.info(
        "Fetched transcript for video {} from Supadata: language={}, segments={}",
        video_id,
        transcript.language_code,
        len(transcript.segments),
    )
    return transcript
